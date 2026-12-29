"""Export a W8A8 device plan in the FlexBal wheel environment, before profiling."""
import argparse
import os
from pathlib import Path
import sys
import uuid

import torch
import torch.distributed as dist


def upstream_inputs(args, rank, world):
    from experiments.megamoe.tests.bf16.test_mega_moe import make_inputs
    from experiments.megamoe.tests.w8a8.run_training import regression_routes

    regression = args.routing_mode.startswith("rank-balanced-")
    options = argparse.Namespace(**vars(args))
    options.routed_scaling_factor = 1.0
    options.topk_weight_dtype, options.topk_weight_values = "fp32", "full"
    if regression:
        options.routing_mode = "balanced"
    inputs = make_inputs(options, rank, world, global_tokens=False)
    if regression:
        options.routing_mode = args.routing_mode
        regression_routes(inputs, options, world)
        inputs["ids"] = inputs["ids"].chunk(world)[rank].contiguous()
    # Same shared masters on every rank, as in run_flexbal_training.py.
    gen = torch.Generator().manual_seed(args.seed + 758)
    shared = tuple((torch.randn(shape, generator=gen) / shape[-1] ** 0.5).bfloat16()
                   for shape in ((1, 2 * args.ffn, args.hidden), (1, args.hidden, args.ffn)))
    return inputs, shared


def pack(pair):
    # FlexBal [E,N,K], [E,N,K/64,2] -> Grad [E,K,N], [E,K/32,N].
    data, sf = pair
    return (data.view(torch.uint8).transpose(1, 2).contiguous().cpu(),
            sf.view(torch.uint8).flatten(2).transpose(1, 2).contiguous().cpu())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="wanhaozhang/DeepEP checkout")
    parser.add_argument("--output", type=Path, required=True)
    for key, default in (("seq", 4096), ("hidden", 3584), ("ffn", 1792), ("topk", 8),
                         ("expert-per-rank", 8), ("seed", 20260825), ("max-recv-tokens", None)):
        parser.add_argument("--" + key, type=int, default=default)
    parser.add_argument("--routing-mode", default="balanced", choices=(
        "balanced", "random", "imbalanced", "rank-balanced-empty", "rank-balanced-random", "rank-balanced-tails"))
    parser.add_argument("--data-profile", choices=("random", "normal", "equal_weights"), default="random")
    parser.add_argument("--flexbal-proportional", action="store_true")
    args = parser.parse_args()
    import torch_npu  # noqa: F401
    from deep_ep_experimental.megamoe import SymmBuffer, prepare_w8a8_weights
    from deep_ep_experimental.megamoe._rank_plan import DeviceRankPlan

    sys.path[:0] = [str(args.root.resolve()), str(args.root.resolve() / "experiments/megamoe/tests/bf16")]
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    args.output.mkdir(parents=True, exist_ok=True)
    # Use a fresh directory; a partial export must never look like a complete run.
    session = [uuid.uuid4().hex if rank == 0 else None]
    dist.broadcast_object_list(session, src=0)
    inputs, shared = upstream_inputs(args, rank, world)
    local = args.expert_per_rank
    buf = SymmBuffer(dist.group.WORLD, world * local, args.seq, args.topk, args.hidden, args.ffn,
                     mma_type="fp8xfp8", need_grad=True, num_shared_experts=1,
                     ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]), max_recv_tokens=args.max_recv_tokens,
                     shared_precision="mxfp8", shared_weight_quant="2d", flexbal=True,
                     flexbal_proportional=args.flexbal_proportional, save_dispatched_x=False,
                     fuse_shared_and_redispatch=True, symmetric_weight_layers=1)
    try:
        ids = inputs["ids"].npu()
        physical, mapping, workspace = buf._balance.rank_outputs(ids, False)
        buf._balance.rank_plan(ids, physical, mapping, workspace, buf.max_recv_tokens,
                               args.flexbal_proportional, fixed_owner=False)
        plan = DeviceRankPlan(physical, mapping, workspace, local, buf.max_recv_tokens,
                              args.flexbal_proportional)
        # Check device capacity/status before exporting the actual IDs (never reconstruct quotas).
        _ = plan.is_identity

        def quantize(weights):
            operands = prepare_w8a8_weights(*(w.npu() for w in weights), weight_quant="2d", phase="forward")
            return [pack(w.forward_pair) for w in operands]

        snapshot = dict(session=session[0], rank=rank, world=world,
                        seed=args.seed, routing=args.routing_mode, profile=args.data_profile,
                        proportional=args.flexbal_proportional, capacity=buf.max_recv_tokens,
                        physical=physical.cpu(), mapping=mapping.cpu(),
                        weights=quantize((inputs["w1"], inputs["w2"])), shared=quantize(shared),
                        **{k: inputs[k] for k in ("x", "dy", "ids", "p")})
        dest = args.output / f"rank{rank}.pt"
        with dest.open("xb") as stream:
            torch.save(snapshot, stream)
    finally:
        buf.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
