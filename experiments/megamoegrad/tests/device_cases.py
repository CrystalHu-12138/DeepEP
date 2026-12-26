"""Common launch and checks for random and analytical EP fixtures."""

from dataclasses import dataclass
from typing import Callable

import torch

from experiments.megamoegrad import SavedMetadata, SymBuffer, megamoe_backward, save_metadata
from .reference import make_batch, mx, reference, saved_gate, shared_weights, weight_pair


def expect_pipeline(cfg, tables):
    """Test fixtures bind 32 groups and only publish active replica assignments."""
    if (cfg.h, cfg.i, cfg.local) != (3584, 1792, 8) or cfg.capacity > 8192:
        return False
    return all(len(rows) > 0 and torch.bincount(rows[:, 0].long()).max().item() <= 8192 for rows in tables)


@dataclass
class DeviceCase:
    meta: SavedMetadata
    dy: torch.Tensor
    inputs: dict
    check: Callable | None
    pipelined: bool = False

    def outputs(self, accumulate):
        b = self.meta.buffer
        cfg = b.layout

        def weight(*shape):
            return torch.full(shape, 1.0 if accumulate else float("nan"), device=b.device, dtype=torch.float32)

        result = dict(
            dx=torch.full_like(self.dy, float("nan")),
            dp=torch.full_like(b.prob, float("nan")),
            dw1=weight(cfg.local, cfg.h, 2 * cfg.i),
            dw2=weight(cfg.local, cfg.i, cfg.h),
        )
        if self.meta.shared:
            result.update(shared_dw1=weight(cfg.h, 2 * cfg.i), shared_dw2=weight(cfg.i, cfg.h))
        return result

    def launch(self, out, accumulate, barrier, timer=False):
        b = self.meta.buffer
        # No rank enters the kernel while another is still computing its CPU oracle.
        torch.npu.synchronize()
        barrier()
        events = megamoe_backward(
            b,
            self.dy,
            out["dx"],
            out["dp"],
            out["dw1"],
            out["dw2"],
            self.meta,
            shared_l1_weight_grad=out.get("shared_dw1"),
            shared_l2_weight_grad=out.get("shared_dw2"),
            accumulate_weight_grad=accumulate,
            timer=timer,
            **self.inputs,
        )
        torch.npu.synchronize()
        status, pipelined = b.status.item(), b.used_pipeline.item()
        if status or pipelined != int(self.pipelined):
            raise AssertionError(
                f"rank={b.rank} status={status} used_pipeline={pipelined}, expected {int(self.pipelined)}"
            )
        if timer:
            start, end = events
            return start.elapsed_time(end) * 1000  # microseconds

    def validate(self, barrier):
        if self.check is None:
            raise ValueError("prepare the CPU reference before validating")
        report = {}
        for accumulate, mode in ((False, "overwrite"), (True, "accumulate")):
            first = self.outputs(accumulate)
            self.launch(first, accumulate, barrier)
            again = self.outputs(accumulate)
            self.launch(again, accumulate, barrier)
            for name, value in first.items():
                if not torch.equal(value.view(torch.uint8), again[name].view(torch.uint8)):
                    raise AssertionError(f"rank={self.meta.buffer.rank} {mode} {name} is not bitwise repeatable")
            del again
            report[mode] = self.check(first, accumulate)
            del first
        return report

    def measure(self, barrier, warmup, loops):
        out = self.outputs(False)
        for _ in range(warmup):
            self.launch(out, False, barrier)
        return [self.launch(out, False, barrier, timer=True) for _ in range(loops)]


def error_metrics(name, actual, target):
    """Report whole-tensor error, with an independent threshold per logical expert."""
    a, b = actual.cpu().float(), target.float()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise AssertionError(f"{name} contains NaN or Inf")
    delta = a - b
    groups = len(b) if name in ("dw1", "dw2") else 1
    error = delta.reshape(groups, -1).norm(dim=1)
    norm = b.reshape(groups, -1).norm(dim=1)
    bad = (error > 0.01 * norm + 1e-5).nonzero()
    if len(bad):
        j = int(bad[0, 0])
        raise AssertionError(f"{name}[{j}] error={error[j].item()} target_norm={norm[j].item()}")
    return dict(max_abs=delta.abs().max().item(), rel_l2=(delta.norm() / b.norm().clamp_min(1e-12)).item())


def prepare_random(cfg, rank, storage, peers, args, ids=None):
    world, dev = len(peers), storage.device
    batch = make_batch(cfg, world, args.routing_mode, args.seed, args.flexbal, ids)
    pipelined = args.save_gmm1_output == "bf16" and args.save_shared_gate_up and expect_pipeline(cfg, batch.rows)
    x = batch.x[rank].to(dev)
    buf = SymBuffer(
        cfg,
        storage,
        x,
        batch.ids[rank].to(dev),
        batch.prob[rank].to(dev),
        rank=rank,
        peers=peers,
        cores=32 if pipelined else 0,
    )
    for slot in range(cfg.local):
        weights = weight_pair(cfg.h, cfg.i, args.seed + 100 + rank * cfg.local + slot)
        for (w, sf), (_, data, scale) in zip(((buf.w1, buf.scale_1), (buf.w2, buf.scale_2)), weights):
            w[slot].copy_(data)
            sf[slot].copy_(scale)

    inputs = {}
    shared = args.shared_expert == "fused"
    if args.save_gmm1_output == "bf16":
        inputs["gate_up_out"] = saved_gate(batch, cfg, rank).to(dev)
    if shared:
        w1, w2 = shared_weights(batch, cfg, rank)
        for name, (master, data, scale) in zip(("shared_l1_weight", "shared_l2_weight"), (w1, w2)):
            if args.shared_weight == "mx":
                inputs[name], inputs[name + "_sf"] = data.to(dev), scale.to(dev)
            else:
                inputs[name] = master.bfloat16().to(dev)
        if args.save_shared_gate_up:
            inputs["shared_gate_up_out"] = (mx(batch.x[rank]) @ w1[0]).bfloat16().to(dev)
    rows = batch.rows[rank]
    src, t, lane = rows[:, 1:].long().T
    meta = save_metadata(
        buf,
        rows.to(dev),
        row_prob=batch.prob[src, t, lane].to(dev),
        planned_input=batch.plan.to(dev),
        activation_clamp=args.swiglu_limit,
        shared=shared,
        save_gate="gate_up_out" in inputs,
        save_shared_gate="shared_gate_up_out" in inputs,
    )

    if args.skip_precision:
        return DeviceCase(meta, batch.dy[rank].to(dev), inputs, None, pipelined=pipelined)
    expected = reference(batch, cfg, rank, shared=shared, limit=meta.activation_clamp, pipelined=pipelined)
    dropped = batch.ids[rank] < 0
    empty = torch.bincount(batch.ids[batch.ids >= 0].long(), minlength=world * cfg.local).view(world, -1)[rank] == 0

    def check(outputs, accumulate):
        result = {}
        for name, target in expected.items():
            actual = outputs[name].cpu()
            seed = int(accumulate and name not in ("dx", "dp"))
            result[name] = error_metrics(name, actual, target + seed if seed else target)
            if name == "dp" and actual[dropped].count_nonzero():
                raise AssertionError("dropped route has nonzero dP")
            if name in ("dw1", "dw2") and (actual[empty] != seed).any():
                raise AssertionError(f"empty expert changed {name}")
        return result

    return DeviceCase(meta, batch.dy[rank].to(dev), inputs, check, pipelined=pipelined)
