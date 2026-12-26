"""Run one MegaMoEGrad case with python (EP1) or torchrun (EP>1)."""

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import torch

if not __package__:
    # Prefer the installed DeepEP native wheel over the source-only deep_ep package.
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from experiments.megamoegrad import Layout
from experiments.megamoegrad.tests import check_ep32
from experiments.megamoegrad.tests.device_cases import prepare_random
from experiments.megamoegrad.tests.reference import MODES


def parse_args(argv, world):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", metavar="small|ep", help="random reference or one remote replica per expert")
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
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--loops", type=int, default=0, help="timed overwrite launches, disabled by default")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not 1 <= world <= 64 or not 1 <= args.timeout <= 3600:
        parser.error("expected 1..64 ranks and timeout in [1,3600] seconds")
    if args.loops < 0 or args.warmup < 0 or (args.skip_precision and not args.loops):
        parser.error("use nonnegative iteration counts and enable precision or timing")
    if args.swiglu_limit is not None and (not math.isfinite(args.swiglu_limit) or args.swiglu_limit <= 0):
        parser.error("--swiglu-limit must be finite and positive")
    if args.microbatch < 0 or (args.microbatch and not args.routes):
        parser.error("--microbatch selects a nonnegative index from --routes")

    # Keep --case ep32 and other epN spellings as size-checked aliases.
    if args.case is None:
        args.case = "ep" if args.ep is not None else "small"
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
        parser.error("use --case ep for the full analytical fixture")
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


def mapped_window(runtime, group, dev, size):
    from deep_ep._native import require_native

    native = require_native("MegaMoEGrad validation")
    base = native.megamoe_workspace_address(runtime.native)
    if not base:
        raise RuntimeError("DeepEP returned a null MegaMoE workspace")
    pad = -base % 512
    if len(set(group.all_gather(pad, "alignment"))) != 1:
        raise RuntimeError("different SHMEM alignment on different ranks")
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


def run(args, cfg, dev, group=None, runtime=None):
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
    if args.case == "ep":
        case = check_ep32.prepare_ep32(storage, peers, rank, args.routing_mode == "rank-balanced-tails", cfg)
    else:
        case = prepare_random(cfg, rank, storage, peers, args, ids)
    local = dict(rank=rank, rows=len(case.meta.rows))
    if args.case == "ep":
        local["replica_experts"] = case.meta.planned_input[rank].cpu().tolist()
        local["slot_rows"] = torch.bincount(case.meta.rows[:, 0].cpu().long(), minlength=2 * cfg.local).tolist()
    if not args.skip_precision:
        local["precision"] = case.validate(barrier)
        local["bitwise_repeatable"] = True
    if args.loops:
        local["samples_us"] = case.measure(barrier, args.warmup, args.loops)
    results = group.all_gather(local, "results") if group else [local]
    report = dict(config=config, world=world, block_rows=256, used_pipeline=case.pipelined, ranks=results)
    report["used_token256"] = report["used_pipeline"]  # Preserve existing report readers.
    if args.loops:
        report["timing"] = timing_summary([r["samples_us"] for r in results])
    if rank == 0:
        encoded = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(encoded + "\n", encoding="utf-8")
        print(encoded, flush=True)


def main():
    world = int(os.environ.get("WORLD_SIZE", 1))
    args, cfg = parse_args(sys.argv[1:], world)
    import torch_npu  # noqa: F401

    dev = torch.device("npu", int(os.environ.get("LOCAL_RANK", 0)))
    torch.npu.set_device(dev)
    if world == 1:
        return run(args, cfg, dev)
    from deep_ep._store import StoreGroup
    from deep_ep_experimental.megamoe.api import _MegaRuntime

    group = StoreGroup.from_env(timeout=args.timeout, bf16=True)
    try:
        unit = 2 << 20
        capacity = (cfg.size + 511 + unit - 1) // unit * unit
        # bf16=True selects the training MTE window with support for >1 GiB.
        runtime = _MegaRuntime(group, capacity, timeout=args.timeout, bf16=True)
        run(args, cfg, dev, group, runtime)
        group.barrier("release-window")
        runtime.close()
        group.close()
    except BaseException as exc:
        group.abort(str(exc))
        raise


if __name__ == "__main__":
    main()
