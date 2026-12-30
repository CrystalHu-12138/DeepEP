"""Run one MegaMoEGrad case with python (EP1) or torchrun (EP>1)."""

import argparse
import ctypes as ct
from dataclasses import replace
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

if not __package__:
    # Prefer the installed DeepEP native wheel over the source-only deep_ep package.
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from experiments.megamoegrad import Layout
from experiments.megamoegrad.timer import CAPTURE_STEPS, DISCARD_STEPS, compare_ranks, rank_details
from experiments.megamoegrad.tests import check_ep32
from experiments.megamoegrad.tests.device_cases import prepare_random
from experiments.megamoegrad.tests.reference import MODES


def parse_args(argv, world):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", metavar="small|ep", help="small random reference or FlexBal EP snapshot")
    parser.add_argument("--flexbal-input", type=Path, help="snapshot directory from export_flexbal.py (selects ep)")
    parser.add_argument("--analytical", action="store_true", help="legacy fixed-replica EP fixture")
    parser.add_argument("--ep", type=int, help="EP group size, must match torchrun WORLD_SIZE (selects --case ep)")
    parser.add_argument("--routing-mode", choices=MODES, default="balanced")
    for name in ("seq", "hidden", "ffn", "topk", "expert-per-rank"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--flexbal", action="store_true", help="split logical experts across physical slots")
    parser.add_argument("--routes", type=Path, help="replay int32 NPY or NPZ logical expert IDs")
    parser.add_argument("--route-key", default="skew")
    parser.add_argument("--microbatch", type=int, default=0)
    parser.add_argument("--save-gmm1-output", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--shared-expert", choices=("off", "fused"))
    parser.add_argument("--shared-weight", choices=("bf16", "mx"), default="bf16")
    parser.add_argument("--save-shared-gate-up", action=argparse.BooleanOptionalAction)
    parser.add_argument("--swiglu-limit", type=float)
    parser.add_argument("--skip-precision", action="store_true")
    parser.add_argument("--perf", action="store_true", help="one isolated 30-launch profile, report steps 6..30")
    parser.add_argument("--timer-dir", type=Path, help="capture a separate 30-launch device Timer batch")
    parser.add_argument("--profile-dir", type=Path, default=Path("reports/megamoegrad"))
    parser.add_argument("--warmup", type=int, choices=(0,), default=0, help="operator warmups are disabled")
    parser.add_argument("--loops", type=int, choices=(0, CAPTURE_STEPS), default=0, help="--loops 30 implies --perf")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.timer_dir:
        if not 2 <= world <= 8 or args.perf or args.loops:
            parser.error("--timer-dir requires 2 to 8 ranks and a separate invocation from profiling")
        args.perf = True
    if not 1 <= world <= 64 or not 1 <= args.timeout <= 3600:
        parser.error("expected 1..64 ranks and timeout in [1,3600] seconds")
    if args.perf or args.loops:
        args.perf, args.skip_precision, args.loops = True, True, CAPTURE_STEPS
    elif args.skip_precision:
        parser.error("--skip-precision requires --perf")
    if args.swiglu_limit is not None and (not math.isfinite(args.swiglu_limit) or args.swiglu_limit <= 0):
        parser.error("--swiglu-limit must be finite and positive")
    if args.microbatch < 0 or (args.microbatch and not args.routes):
        parser.error("--microbatch selects a nonnegative index from --routes")

    # Keep --case ep32 and other epN spellings as size-checked aliases.
    if args.case is None:
        args.case = "ep" if args.ep is not None or args.flexbal_input or args.analytical else "small"
    if args.case.startswith("ep") and args.case[2:].isdecimal():
        if int(args.case[2:]) != world:
            parser.error("--case epN must match torchrun WORLD_SIZE")
        args.case = "ep"
    if args.case not in ("small", "ep") or (args.ep is not None and args.ep != world):
        parser.error("use --case small or ep and match --ep to torchrun WORLD_SIZE")
    args.ep = world
    full = args.case == "ep"
    dims = ("hidden", "ffn", "expert_per_rank", "seq", "topk")
    model = check_ep32.LAYOUT
    defaults = (model.h, model.i, model.local, model.capacity, model.topk) if full else (256, 256, 2, 129, 2)
    for key, value in zip(dims, defaults):
        if getattr(args, key) is None:
            setattr(args, key, value)
    shape = tuple(getattr(args, key) for key in dims)
    args.shared_expert = args.shared_expert or ("fused" if full else "off")
    if args.save_shared_gate_up is None:
        args.save_shared_gate_up = full
    if args.shared_expert == "off" and (args.save_shared_gate_up or args.shared_weight != "bf16"):
        parser.error("shared options require --shared-expert fused")
    if (not full and (args.analytical or args.flexbal_input)) or (args.analytical and args.flexbal_input):
        parser.error("choose either an EP snapshot or --analytical")
    if full and not args.analytical:
        if (world < 2 or args.topk > world * args.expert_per_rank or args.seq * args.topk < 2 * args.expert_per_rank
                or args.routes or args.shared_expert != "fused" or args.routing_mode != "balanced"):
            parser.error("use export_flexbal.py to choose EP routing, or --analytical for the legacy fixture")
        args.flexbal_input = args.flexbal_input or Path(f"reports/flexbal-ep{world}")
        args.flexbal = True
        args.shared_weight = "mx"
        return args, Layout(*shape, replica_returns=args.expert_per_rank)
    if full:
        if (
            world < 2
            or args.topk > world * args.expert_per_rank
            or args.seq * args.topk < 2 * args.expert_per_rank
            or args.routing_mode not in ("balanced", "rank-balanced-tails")
            or args.routes
            or args.shared_weight != "bf16"
            or not args.save_shared_gate_up
            or args.save_gmm1_output != "bf16"
            or args.swiglu_limit is not None
        ):
            parser.error(
                "ep requires at least two ranks, topk <= EP * L, seq * topk >= 2 * L, fused BF16 shared weights, "
                "both saved gates, no clamp and balanced or rank-balanced-tails routing"
            )
        args.flexbal = True
        return args, Layout(*shape, replica_returns=args.expert_per_rank)
    if args.topk > world * args.expert_per_rank or (world == 1 and args.flexbal):
        parser.error("topk exceeds the expert count or --flexbal has no remote rank")
    if args.routing_mode.startswith("rank-balanced") and (args.topk > world or args.expert_per_rank < 2):
        parser.error("rank-balanced modes need topk <= world and at least two experts per rank")
    if args.routes and args.routing_mode != "balanced":
        parser.error("use either --routes or a generated routing mode")
    if world == check_ep32.P and shape == (model.h, model.i, model.local, model.capacity, model.topk):
        parser.error("use --case ep --analytical for the full analytical fixture")
    capacity = world - 1 if args.routing_mode == "imbalanced" else args.expert_per_rank
    return args, Layout(*shape, replica_returns=capacity if args.flexbal else 0)


def load_routes(args, cfg, world):
    if not args.routes:
        return None
    import numpy as np

    array = np.load(args.routes, allow_pickle=False)
    if isinstance(array, np.lib.npyio.NpzFile):
        with array as archive:
            array = archive[args.route_key]
    if array.ndim == 3:
        array = array[None]
    if (
        array.dtype != np.int32
        or array.ndim != 4
        or args.microbatch >= len(array)
        or array.shape[1:] != (world, cfg.capacity, cfg.topk)
    ):
        raise ValueError("expected int32 [microbatch?, world, seq, topk] covering the requested batch")
    return torch.from_numpy(array[args.microbatch].copy())


def configure_routes(native, qps, policy):
    lib = ct.CDLL(native.shmem_library_path())
    udma = 0x08  # ACLSHMEM_DATA_OP_UDMA
    if policy != "auto":
        if len(policy) != qps or set(policy) - {"0", "1", "x"}:
            raise ValueError("MEGAMOEGRAD_ROUTES requires auto or one 0/1/x per UDMA QP (x keeps the default)")
        if lib.aclshmemx_set_qp_num(udma, qps):
            raise RuntimeError("failed to configure UDMA QP count")
        for qp, layer in enumerate(policy):
            if layer == "x":
                continue
            if lib.aclshmemx_set_qp_net_layer(udma, qp, int(layer)):
                raise RuntimeError(f"failed to select UDMA layer {layer} on QP {qp}")

    def verify(group):
        for peer in range(group.size()):
            if peer == group.rank():
                continue
            layers = []
            for qp in range(qps):
                layer = ct.c_uint32()
                if lib.aclshmemx_get_qp_net_layer(udma, peer, qp, ct.byref(layer)):
                    raise RuntimeError(f"cannot query UDMA layer for peer {peer} QP {qp}")
                layers.append(str(layer.value))
            actual = "".join(layers)
            print(f"UDMA rank={group.rank()} peer={peer} layers={actual}", flush=True)
            if policy != "auto" and any(want != "x" and want != got for want, got in zip(policy, layers)):
                raise RuntimeError(f"unexpected UDMA mapping {actual}, expected {policy}")
    return verify


def create_runtime(group, cfg, timeout):
    from deep_ep._native import require_native
    from deep_ep_experimental.megamoe.api import _MegaRuntime
    from experiments.megamoegrad.backward import window_plan

    plan = window_plan(cfg, group.size())
    qps = plan.qps
    if qps:
        native = require_native("USR-001")
        if (cfg.h, cfg.i, cfg.local, cfg.topk) != (3584, 1792, 8, 8):
            raise ValueError("USR-001 targets H3584 I1792 L8 K8, rebuild without URMA for other shapes")
        if not 2 <= group.size() <= 8 or native.next_instance_id() != 0:
            raise RuntimeError("USR-001 requires a fresh 2 to 8 rank process and SHMEM instance zero")
    options = dict(udma_qps=qps) if qps else {}
    policy = os.environ.get("MEGAMOEGRAD_ROUTES")
    verify = configure_routes(native, qps, policy) if qps and policy else None
    runtime = _MegaRuntime(group, plan.capacity, timeout=timeout, bf16=True, **options)
    if verify:
        try:
            verify(group)
        except Exception:
            runtime.close()
            raise
    if qps and getattr(runtime, "_megamoe_udma_qps", None) != qps:
        runtime.close()
        raise RuntimeError("training wheel did not accept the requested QP count")
    runtime._usr001_window = plan
    return runtime


def mapped_window(runtime, group, dev, size):
    from deep_ep._native import require_native

    native = require_native("MegaMoEGrad validation")
    base = native.megamoe_workspace_address(runtime.native)
    if not base:
        raise RuntimeError("DeepEP returned a null MegaMoE workspace")
    pad = -base % 512
    if len(set(group.all_gather(pad, "alignment"))) != 1:
        raise RuntimeError("different SHMEM alignment on different ranks")
    plan = getattr(runtime, "_usr001_window", None)
    if plan is not None:
        size = plan.mapped_length(base, size)
    if pad + size > runtime.native.capacity:
        raise ValueError("native workspace does not cover the aligned window")
    addr = base + pad
    resolve = ct.CDLL(native.shmem_library_path()).aclshmem_ptr
    resolve.argtypes, resolve.restype = (ct.c_void_p, ct.c_int32), ct.c_void_p
    peers = tuple(resolve(addr, r) for r in range(group.size()))
    if not all(peers) or peers[group.rank()] != addr:
        raise RuntimeError("all peer windows must be directly MTE-addressable")
    # Borrow only. Runtime owns the allocation until all ranks finish their last launch.
    raw = torch._C._construct_storage_from_data_pointer(addr, dev, size)
    storage = torch.empty(0, dtype=torch.uint8, device=dev).set_(raw, 0, (size,), (1,))
    if storage.data_ptr() != addr:
        raise RuntimeError("torch_npu did not preserve the SHMEM base address")
    if plan is not None:
        storage._usr001_window = (addr, plan.qps, size)
    return storage, peers


def timing_summary(samples):
    if not samples or not samples[0] or any(len(s) != len(samples[0]) for s in samples):
        raise ValueError("missing or unaligned samples")
    if any(not math.isfinite(t) or t <= 0 for row in samples for t in row):
        raise ValueError("invalid device duration")
    slowest = [max(row) for row in zip(*samples)]
    ordered = sorted(slowest)
    return dict(
        round_max_us=slowest,
        mean_us=sum(ordered) / len(ordered),
        p50_us=ordered[math.ceil(0.50 * len(ordered)) - 1],
        p95_us=ordered[math.ceil(0.95 * len(ordered)) - 1],
    )


def write_report(report, output):
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded, flush=True)


def profile(args, world):
    """Keep profiler startup, shutdown, CSV parsing and CPU aggregation outside the NPU worker."""
    rank = int(os.environ.get("RANK", 0))
    args.profile_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=f"rank{rank:04d}_", dir=args.profile_dir)).resolve()
    # The kernel uses a direct C launch. Submit torch.exp directly too, so
    # queued Python operators cannot be overtaken by the first mixed kernel.
    env = dict(os.environ, MEGAMOEGRAD_PROFILE_WORKER="1", TASK_QUEUE_ENABLE="0", ASCEND_LAUNCH_BLOCKING="0")
    subprocess.run(
        [
            "msprof",
            f"--output={directory}",
            "--type=text",
            "--task-time=on",
            sys.executable,
            str(Path(__file__).resolve()),
            *sys.argv[1:],
        ],
        env=env,
        check=True,
    )
    local = rank_details(directory, rank)
    if "timed" in local["name"].lower():
        raise ValueError(f"unexpected instrumented kernel in ordinary performance capture: {directory}")
    if world > 1:
        from deep_ep._store import StoreGroup
        from torch.distributed import TCPStore

        store = TCPStore(
            os.environ["MASTER_ADDR"],
            int(os.environ["MASTER_PORT"]),
            None,
            False,
            timedelta(seconds=args.timeout),
            use_libuv=False,
        )
        # Use a different namespace from the worker's SHMEM bootstrap.
        key = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
        group = StoreGroup(store, rank, world, prefix=f"megamoegrad/profiles/{key}", timeout=args.timeout, bf16=True)
        results = group.all_gather(local, "profile")
        group.close()
    else:
        results = [local]
    if rank == 0:
        report = compare_ranks(results)
        report.update(
            config=json.loads(json.dumps(vars(args), default=str)),
            world=world,
            capture_steps=CAPTURE_STEPS,
            first_step=DISCARD_STEPS + 1,
            timing=timing_summary([r["samples_us"] for r in results]),
        )
        write_report(report, args.output)


def run(args, cfg, dev, group=None, runtime=None, batch=None):
    rank, world = (group.rank(), group.size()) if group else (0, 1)
    barrier = group.barrier if group else lambda: None
    ids = load_routes(args, cfg, world)
    config = json.loads(json.dumps(vars(args), default=str))
    if ids is not None:
        config["routes_sha256"] = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    if group:
        if any(c != config for c in group.all_gather(config, "case")):
            raise ValueError("ranks disagree on the test configuration or replay data")
        storage, peers = mapped_window(runtime, group, dev, cfg.size)
    else:
        storage = torch.empty(cfg.size, dtype=torch.uint8, device=dev)
        peers = (storage.data_ptr(),)
    storage[:512].zero_()
    if args.flexbal_input and batch is None:
        raise ValueError("EP replay requires a loaded FlexBal snapshot")
    if args.analytical:
        case = check_ep32.prepare_ep32(
            storage, peers, rank, args.routing_mode == "rank-balanced-tails", cfg, skip_precision=args.perf
        )
    else:
        case = prepare_random(cfg, rank, storage, peers, args, ids, batch=batch)
    if args.perf:
        # HCCL and StoreGroup have different roles. No CPU validation,
        # metadata reads or cross-rank reports in the performance worker.
        if args.timer_dir or world > 1:
            # Runtime.close synchronizes its stream. Only hand the case back
            # for teardown after the stream has asynchronously notified us.
            from experiments.megamoegrad.tests.capture_timer import capture
            capture(case, args.timer_dir, rank)
        else:
            case.enqueue_batch()
        return case
    local = dict(rank=rank, rows=len(case.meta.rows))
    if args.case == "ep" or args.flexbal:
        local["replica_experts"] = case.meta.planned_input[rank].cpu().tolist()
        local["slot_rows"] = torch.bincount(case.meta.rows[:, 0].cpu().long(), minlength=2 * cfg.local).tolist()
        local["active_replicas"] = sum(n > 0 for n in local["slot_rows"][cfg.local:])
    local["precision"] = case.validate(barrier)
    local["bitwise_repeatable"] = True
    results = group.all_gather(local, "results") if group else [local]
    report = dict(config=config, world=world, block_rows=256, used_pipeline=case.used_pipeline, ranks=results)
    report["used_token256"] = report["used_pipeline"]  # Preserve existing report readers.
    if rank == 0:
        write_report(report, args.output)


def main():
    world = int(os.environ.get("WORLD_SIZE", 1))
    args, cfg = parse_args(sys.argv[1:], world)
    batch = None
    profiling = args.perf and not args.timer_dir and os.environ.get("MEGAMOEGRAD_PROFILE_WORKER") != "1"
    if args.flexbal_input:
        from experiments.megamoegrad.tests.flexbal_snapshot import load_snapshot, snapshot_info

        path = args.flexbal_input / "rank0.pt"
        if not path.is_file():
            raise FileNotFoundError(f"{path}: run export_flexbal.py first or select --analytical")
        if profiling:
            part = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            info = snapshot_info(part)
        else:
            batch, returns, info = load_snapshot(args.flexbal_input, cfg, world)
            cfg = replace(cfg, replica_returns=returns)
        args.snapshot = info
        args.seed, args.routing_mode = info["seed"], info["routing"]
    if profiling:
        return profile(args, world)
    import torch_npu  # noqa: F401

    dev = torch.device("npu", int(os.environ.get("LOCAL_RANK", 0)))
    torch.npu.set_device(dev)
    if args.perf:
        import torch.distributed as dist

        init = dict(store=dist.HashStore(), rank=0, world_size=1) if world == 1 else {}
        dist.init_process_group("hccl", timeout=timedelta(seconds=args.timeout), **init)
    try:
        if args.perf and world > 1:
            # Construct HCCL channels before entering the fixed workload. Some
            # torch_npu builds otherwise initialize streams inside all_reduce.
            pg = dist.distributed_c10d._get_default_group()
            init = getattr(pg._get_backend(dev), "get_hccl_comm_name", None)
            if init is not None:
                init(pg.rank(), init_comm=True)
        _case = run_worker(args, cfg, dev, world, batch)
    finally:
        if args.perf:
            dist.destroy_process_group()


def run_worker(args, cfg, dev, world, batch=None):
    if world == 1:
        return run(args, cfg, dev)
    from deep_ep._store import StoreGroup

    group = StoreGroup.from_env(timeout=args.timeout, bf16=True)
    try:
        runtime = create_runtime(group, cfg, args.timeout)
        case = run(args, cfg, dev, group, runtime, batch)
        # Resource teardown is separate from the enqueue-only workload. The
        # training runtime owns the current stream and its mapped peer memory.
        if not args.perf:
            group.barrier("release-window")
        runtime.close()
        group.close()
        return case
    except BaseException as exc:
        group.abort(str(exc))
        raise


if __name__ == "__main__":
    main()
