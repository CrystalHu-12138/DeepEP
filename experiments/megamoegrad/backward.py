"""Validate input tensors and submit one mixed Ascend kernel."""
import ctypes as ct
import functools
from pathlib import Path

import torch

from .metadata import MAX_RANKS, check


class _Config(ct.Structure):
    """Scalar launch parameters in the order of layout::Config."""

    _fields_ = [
        (key, ct.c_uint32)
        for key in (
            "hidden", "intermediate_hidden", "num_local_experts", "num_max_tokens_per_rank",
            "num_topk", "num_return_slots", "rank_idx", "num_ranks", "num_aic", "num_tokens",
            "num_rows", "shared_intermediate_hidden", "accumulate_weight_grad",
        )
    ] + [("activation_clamp", ct.c_float)]


class _KernelArgs(ct.Structure):
    _fields_ = [
        (key, ct.c_uint64)
        for key in (
            "x", "dy", "dx", "dp", "dw1", "dw2", "rows", "row_prob", "prob", "plan", "gate",
            "shared_gate", "shared_w1", "shared_w2", "shared_sf1", "shared_sf2", "shared_dw1",
            "shared_dw2", "scratch",
        )
    ] + [("peers", ct.c_uint64 * MAX_RANKS), ("config", _Config)]


@functools.lru_cache(maxsize=None)
def _launcher(device):
    lib = ct.CDLL(str(Path(__file__).with_name("libmegamoegrad.so")))
    fn = lib.megamoegrad_launch
    fn.argtypes = [ct.c_void_p, ct.POINTER(_KernelArgs)]
    fn.restype = ct.c_int
    capacity = lib.megamoegrad_tile_capacity
    capacity.argtypes = [ct.POINTER(_KernelArgs)]
    capacity.restype = ct.c_uint64
    cores = lib.megamoegrad_cores(device.index)
    if cores <= 0:
        raise RuntimeError(f"cannot query Cube core count on {device} ({cores})")
    return fn, cores, capacity


def _shared(b, weights, grads):
    w1, w2, sf1, sf2 = weights
    if w1 is None or w2 is None or w2.ndim != 2:
        raise ValueError("shared weights must be supplied as a pair")
    h, mid = b.layout.h, w2.shape[0]
    if not mid or mid % 256 or 2*h*mid >= 2**32:
        raise ValueError("invalid shared intermediate dimension")
    for w, sf, grad, shape in zip((w1, w2), (sf1, sf2), grads, ((h, 2*mid), (mid, h))):
        check(w, shape, torch.bfloat16 if sf is None else torch.uint8, b.device, "shared weight")
        if sf is not None:
            check(sf, (shape[0] // 32, shape[1]), torch.uint8, b.device, "shared scale")
        if grad is not None:
            check(grad, shape, torch.float32, b.device, "shared weight gradient")
    return mid


def _workspace_bytes(h, mid, shared, tokens, count, world, capacity):
    # Conservative capacity for one bounded chunk, independent of routing,
    # expert counts and assignments. All suballocation happens on device.
    width = max(mid, shared)
    weights = 15*h*width + (12*h*mid if world > 1 else 0)
    chunk = 512 * (13*h + 30*width + 96)
    shared_dx = (tokens + 63)*h*4 if shared else 0
    return max(weights + chunk + shared_dx, 4*capacity*world) + count*4


@torch.no_grad()
def megamoe_backward(symbuffer, y_grad, x_grad, prob_grad, w1_grad, w2_grad, saved_metadata, *,
                     shared_l1_weight_grad=None, shared_l2_weight_grad=None,
                     gate_up_out=None, shared_gate_up_out=None, shared_l1_weight=None,
                     shared_l2_weight=None, shared_l1_weight_sf=None, shared_l2_weight_sf=None,
                     accumulate_weight_grad=False, timer=False):
    """One asynchronous launch. Device input errors are reported in symbuffer.status."""
    b, meta = symbuffer, saved_metadata
    if (b is not meta.buffer or b.x is not meta.versions[0][0] or b.storage is not meta.versions[1][0]
            or b.prob is not meta.versions[2][0] or any(v._version != version for v, version in meta.versions)):
        raise ValueError("wrong or overwritten forward context")
    cfg, dev, n = b.layout, b.device, meta.num_tokens
    h, mid, count, world = cfg.h, cfg.i, meta.rows.shape[0], len(b.peers)
    for x, shape, dtype, name in (
        (y_grad, (n, h), torch.bfloat16, "y_grad"), (x_grad, (n, h), torch.bfloat16, "x_grad"),
        (prob_grad, (n, cfg.topk), torch.float32, "prob_grad"),
        (w1_grad, (cfg.local, h, 2*mid), torch.float32, "w1_grad"),
        (w2_grad, (cfg.local, mid, h), torch.float32, "w2_grad"),
    ):
        check(x, shape, dtype, dev, name)
    if (gate_up_out is not None, shared_gate_up_out is not None) != (meta.save_gate, meta.save_shared_gate):
        raise ValueError("saved activation policy differs from forward")
    if gate_up_out is not None:
        check(gate_up_out, (count, 2*mid), torch.bfloat16, dev, "gate_up_out")
    sw = shared_l1_weight, shared_l2_weight, shared_l1_weight_sf, shared_l2_weight_sf
    sg = shared_l1_weight_grad, shared_l2_weight_grad
    width = 0
    if meta.shared:
        width = _shared(b, sw, sg)
        if shared_gate_up_out is not None:
            check(shared_gate_up_out, (n, 2*width), torch.bfloat16, dev, "shared_gate_up_out")
    elif any(t is not None for t in sw + sg):
        raise ValueError("shared branch was disabled in forward")

    outputs = (x_grad, prob_grad, w1_grad, w2_grad, *sg)
    views = (y_grad, b.x, b.storage, b.prob, b.indices, meta.rows, meta.row_prob,
             meta.planned_input, gate_up_out, shared_gate_up_out, *sw)
    ranges = [(x.data_ptr(), x.data_ptr() + x.numel() * x.element_size())
              for x in views if x is not None and x.numel()]
    for out in outputs:
        if out is None or not out.numel():
            continue
        begin = out.data_ptr()
        end_ptr = begin + out.numel() * out.element_size()
        if any(lo < end_ptr and begin < hi for lo, hi in ranges):
            raise ValueError("gradient buffer overlaps an input or another output")
        ranges.append((begin, end_ptr))

    with torch.npu.device(dev):
        launch, available, tile_capacity = _launcher(dev)
        if b.cores > available:
            raise ValueError(f"requested {b.cores} groups, device has {available}")
        size = _workspace_bytes(h, mid, width, n, count, world, cfg.capacity)
        tensors = (b.x, y_grad, x_grad, prob_grad, w1_grad, w2_grad, meta.rows, meta.row_prob,
                   b.prob, meta.planned_input, gate_up_out, shared_gate_up_out, *sw, *sg)
        config = _Config(
            h, mid, cfg.local, cfg.capacity, cfg.topk, cfg.replica_returns, b.rank, world,
            b.cores or available, n, count, width, bool(accumulate_weight_grad), meta.activation_clamp,
        )
        args = _KernelArgs(
            *(x.data_ptr() if x is not None else 0 for x in tensors), 0,
            (ct.c_uint64 * MAX_RANKS)(*b.peers), config,
        )
        size = max(size, tile_capacity(ct.byref(args)))
        workspace = torch.empty(size, dtype=torch.uint8, device=dev)
        args.scratch = workspace.data_ptr()
        if timer:
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            start.record()
        status = launch(torch.npu.current_stream(dev).npu_stream, ct.byref(args))
        if status:
            raise RuntimeError(f"MegaMoEGrad launch failed with ACL error {status}")
        for out in outputs:
            if out is not None:
                torch.autograd.graph.increment_version(out)
        if timer:
            end.record()
            return start, end
