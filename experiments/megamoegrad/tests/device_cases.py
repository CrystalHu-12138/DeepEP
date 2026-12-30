"""Common launch and checks for random and analytical EP fixtures."""

from dataclasses import dataclass
from typing import Callable

import torch

from experiments.megamoegrad import SavedMetadata, SymBuffer, allocate_timer, megamoe_backward, save_metadata
from experiments.megamoegrad.backward import _prepare, _submit
from experiments.megamoegrad.timer import CAPTURE_STEPS
from .reference import batch_weights, make_batch, mx, reference, saved_gate, shared_weights


@dataclass
class DeviceCase:
    meta: SavedMetadata
    dy: torch.Tensor
    inputs: dict
    check: Callable | None
    used_pipeline: bool = False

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

    def launch(self, out, accumulate, barrier):
        """Synchronous correctness check only. Performance runs use enqueue_batch."""
        b = self.meta.buffer
        # No rank enters the kernel while another is still computing its CPU oracle.
        torch.npu.synchronize()
        barrier()
        megamoe_backward(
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
            **self.inputs,
        )
        torch.npu.synchronize()
        status, pipelined = b.status.item(), b.used_pipeline.item()
        self.used_pipeline = pipelined == 1
        if status or not self.used_pipeline:
            raise AssertionError(f"rank={b.rank} status={status} used_pipeline={pipelined}, expected 1")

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
                    a,b = value.cpu(),again[name].cpu()
                    diff = (a != b).nonzero()
                    indices = tuple(diff[:8].T)
                    print(f"rank={self.meta.buffer.rank} mismatch {name} {len(diff)} {diff[:8].tolist()} first={a[indices].tolist()} again={b[indices].tolist()}",flush=True)
                    raise AssertionError(f"rank={self.meta.buffer.rank} {mode} {name} is not bitwise repeatable")
            del again
            report[mode] = self.check(first, accumulate)
            del first
        return report

    def enqueue_timer(self, group=None, *, capacity=4096):
        return self.enqueue_batch(group, timer_capacity=capacity)

    @torch.no_grad()
    def enqueue_batch(self, group=None, *, timer_capacity=None):
        """Queue one fixed window. Only the diagnostic variant writes device traces."""
        import torch.distributed as dist

        b = self.meta.buffer
        if dist.get_world_size(group) != len(b.peers) or dist.get_rank(group) != b.rank:
            raise ValueError("the HCCL group must match the symmetric window")
        with torch.npu.device(b.device):
            out = self.outputs(False)
            traces = None if timer_capacity is None else allocate_timer(b, timer_capacity, steps=CAPTURE_STEPS)
            slices = (None,) * CAPTURE_STEPS if traces is None else traces.unbind()
            launch, args, workspace, outputs = _prepare(
                b,
                self.dy,
                out["dx"],
                out["dp"],
                out["dw1"],
                out["dw2"],
                self.meta,
                shared_l1_weight_grad=out.get("shared_dw1"),
                shared_l2_weight_grad=out.get("shared_dw2"),
                trace=slices[0],
                **self.inputs,
            )
            stream = torch.npu.current_stream(b.device).npu_stream
            token = torch.ones(128, dtype=torch.float32, device=b.device)
            x = torch.zeros((20000, 30000), dtype=torch.float32, device=b.device)
            buf = torch.empty_like(x)
            # Keep all resources alive until the last submission. No wait(), event
            # recording, status readback, profiler step or trailing synchronization.
            self._batch_resources = (workspace, outputs, traces, token, x, buf)
            self._collective = dist.all_reduce(token, group=group, async_op=True)
            torch.npu.synchronize()
            for _ in range(20):
                torch.exp(x, out=buf)
            for trace in slices:
                _submit(launch, stream, args, outputs, trace)
            return traces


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


def prepare_random(cfg, rank, storage, peers, args, ids=None, *, batch=None):
    world, dev = len(peers), storage.device
    if batch is None:
        batch = make_batch(cfg, world, args.routing_mode, args.seed, args.flexbal, ids)
    x = batch.x[rank].to(dev)
    buf = SymBuffer(
        cfg,
        storage,
        x,
        batch.ids[rank].to(dev),
        batch.prob[rank].to(dev),
        rank=rank,
        peers=peers,
    )
    for slot in range(cfg.local):
        weights = batch_weights(batch, cfg, rank, slot)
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
        return DeviceCase(meta, batch.dy[rank].to(dev), inputs, None)
    expected = reference(batch, cfg, rank, shared=shared, limit=meta.activation_clamp)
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

    return DeviceCase(meta, batch.dy[rank].to(dev), inputs, check)
