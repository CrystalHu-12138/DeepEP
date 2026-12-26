"""Host tiling and stream submission for the 950 DT mixed kernel."""
import ctypes as ct
import functools
import struct
from pathlib import Path

import torch

from .metadata import align, check


F32, BF16, PAIR, WEIGHT, TRANSPOSE_WEIGHT, TRANSPOSE_BF16 = range(6)


class _Phase(ct.Structure):
    _fields_ = [("cube", ct.c_uint64 * 7), ("vec", ct.c_uint64 * 11), ("comm", ct.c_uint64 * 6)]


@functools.lru_cache(maxsize=None)
def _launcher(device):
    lib = ct.CDLL(str(Path(__file__).with_name("libmegamoegrad.so")))
    fn = lib.megamoegrad_launch
    fn.argtypes = [ct.c_void_p, ct.c_uint, ct.POINTER(_Phase), ct.c_uint]
    fn.restype = ct.c_int
    cores = lib.megamoegrad_cores(device.index)
    if cores <= 0:
        raise RuntimeError(f"cannot query Cube core count on {device} ({cores})")
    return fn, cores


class _Queue:
    """One job per role per phase. The device orders phases within a launch."""

    def __init__(self, buf):
        self.buf = buf
        self.launch, available = _launcher(buf.device)
        self.cores = buf.cores or available
        if self.cores > available:
            raise ValueError(f"requested {self.cores} groups, device has {available}")
        self.jobs = []
        self.live = []

    def submit(self, *, cube=(), vec=(), comm=()):
        if not (cube or vec or comm):
            return
        job = _Phase()
        for args, fields in ((cube, job.cube), (vec, job.vec), (comm, job.comm)):
            for i, arg in enumerate(args):
                if isinstance(arg, torch.Tensor):
                    self.live.append(arg)
                    arg = arg.data_ptr()
                fields[i] = 0 if arg is None else arg
        self.jobs.append(job)

    def flush(self):
        if self.jobs:
            jobs = (_Phase * len(self.jobs))(*self.jobs)
            stream = torch.npu.current_stream(self.buf.device).npu_stream
            status = self.launch(stream, self.cores, jobs, len(jobs))
            if status:
                raise RuntimeError(f"MegaMoEGrad launch failed with ACL error {status}")
            self.jobs.clear()
            self.live.clear()

    def allocate(self, *shape, dtype=torch.float32):
        return torch.empty(shape, device=self.buf.device, dtype=dtype)

    def pack(self, data, fmt, lines, depth, tile, *, sf=None, dw=False, cube=(), comm=()):
        out = self.allocate(align(lines, tile) * align(depth, 128) * 33 // 32, dtype=torch.uint8)
        self.submit(vec=(2, data, sf, out, fmt, lines, depth, self.buf.layout.pair_pitch, tile, dw),
                    cube=cube, comm=comm)
        return out

    def weight(self, w, sf, *, transpose=False, **jobs):
        a, b = w.shape
        if transpose:
            fmt = TRANSPOSE_BF16 if sf is None else TRANSPOSE_WEIGHT
            return self.pack(w, fmt, b, a, 256, sf=sf, **jobs)
        return self.pack(w, BF16 if sf is None else WEIGHT, a, b, 256, sf=sf, **jobs)


def _add(dst, src):
    return 5, dst, src, dst.numel()


def _window(src, dst, nbytes):
    return 1, src, dst, None, nbytes, 1


def _expert(q, rows, weights, grads, gate, limit, *, routes=None, prob=None, remote=0, accumulate=False,
            received=None, prefetch=()):
    """One physical slot. All M/K tails are padded only in the tile packer."""
    b, cfg = q.buf, q.buf.layout
    w1, w2, sf1, sf2 = weights
    h, mid = w2.shape[1], w2.shape[0]
    routed = routes is not None
    m, k = align(rows, 64), align(rows, 128)
    first, second = grads
    if remote:
        # Independent contribution buffer, ordered dW1 then dW2.
        both = q.allocate(3 * h * mid)
        first, second = both[:2*h*mid].view(h, 2*mid), both[2*h*mid:].view(mid, h)
        accumulate = False
    pair = received if routed else b.peers[b.rank] + cfg.pair
    w22 = q.weight(w2, sf2)
    d = pair.data_ptr() if routed else pair
    d += h + h // 32
    dy = q.pack(d, PAIR, rows, h, 64)
    du = q.allocate(m, mid)
    c3 = (1, dy, w22, du, m, mid, h)
    # Overlap C3 with DS or the first operand of the recomputation.
    if second is not None:
        ds = q.pack(d, PAIR, h, rows, 256, dw=True, cube=c3, comm=prefetch)
        c3 = ()
    elif prefetch:
        q.submit(cube=c3, comm=prefetch)
        c3 = ()
    if gate is None:
        xh = q.pack(pair, PAIR, rows, h, 64, cube=c3)
        w1t = q.weight(w1, sf1, transpose=True)
        recomputed = q.allocate(m, 2*mid)
        c3 = (1, xh, w1t, recomputed, m, 2*mid, h)
    else:
        recomputed = None
    if first is not None:
        xs = q.pack(pair if routed else b.x, PAIR if routed else BF16, h, rows, 128, dw=True, cube=c3)
        c3 = ()
    q.submit(cube=c3)

    u = q.allocate(rows, mid) if second is not None else None
    z = q.allocate(rows, 2*mid)
    dp = q.allocate(rows, 8) if routed else None
    q.submit(vec=(3, gate, recomputed, du, prob, u, z, dp, rows, mid, limit))
    a5 = (4, dp, None, routes, 32, rows) if routed else ()
    c4 = ()
    if second is not None:
        us = q.pack(u, F32, mid, rows, 128, dw=True, comm=a5)
        a5 = ()
        dw2 = q.allocate(mid, h) if accumulate else second
        c4 = (2, us, ds, dw2, mid, h, k)
    zh = q.pack(z, F32, rows, 2*mid, 64, cube=c4, comm=a5)
    w11 = q.weight(w1, sf1)
    dx = q.allocate(m, h)
    c5 = (1, zh, w11, dx, m, h, 2*mid)
    if first is not None:
        zs = q.pack(z, F32, 2*mid, rows, 256, dw=True, cube=c5)
        dw1 = q.allocate(h, 2*mid) if accumulate else first
        c6 = (2, xs, zs, dw1, h, 2*mid, k)
    else:
        q.submit(cube=c5)
        c6 = ()
    a7 = (3, dx, None, routes, h * 4, rows) if routed else ()
    q.submit(cube=c6, comm=a7, vec=_add(second, dw2) if accumulate and second is not None else ())
    if accumulate and first is not None:
        q.submit(vec=_add(first, dw1))
    if remote:
        q.submit(comm=_window(both, remote, cfg.grad_stride))
    q.flush()
    return None if routed else dx


def _shared(b, weights, grads):
    w1, w2, sf1, sf2 = weights
    if w1 is None or w2 is None or w2.ndim != 2:
        raise ValueError("shared weights must be supplied as a pair")
    h, mid = b.layout.h, w2.shape[0]
    if not mid or mid % 256 or 2*h*mid >= 2**32 or 2*b.layout.capacity*mid >= 2**32:
        raise ValueError("invalid shared intermediate dimension")
    for w, sf, grad, shape in zip((w1, w2), (sf1, sf2), grads, ((h, 2*mid), (mid, h))):
        check(w, shape, torch.bfloat16 if sf is None else torch.uint8, b.device, "shared weight")
        if sf is not None:
            check(sf, (shape[0] // 32, shape[1]), torch.uint8, b.device, "shared scale")
        if grad is not None:
            check(grad, shape, torch.float32, b.device, "shared weight gradient")
    return mid


@torch.no_grad()
def megamoe_backward(symbuffer, y_grad, x_grad, prob_grad, w1_grad, w2_grad, saved_metadata, *,
                     shared_l1_weight_grad=None, shared_l2_weight_grad=None,
                     gate_up_out=None, shared_gate_up_out=None, shared_l1_weight=None,
                     shared_l2_weight=None, shared_l1_weight_sf=None, shared_l2_weight_sf=None,
                     accumulate_weight_grad=False, timer=False):
    """Submit on the current torch_npu stream. Outputs are caller-owned."""
    b, meta = symbuffer, saved_metadata
    if (b is not meta.buffer or b.x is not meta.versions[0][0] or b.storage is not meta.versions[1][0]
            or any(v._version != version for v, version in meta.versions)):
        raise ValueError("wrong or overwritten forward context")
    cfg, dev, n = b.layout, b.device, meta.num_tokens
    h, mid = cfg.h, cfg.i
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
        check(gate_up_out, (len(meta.row_prob), 2*mid), torch.bfloat16, dev, "gate_up_out")
    sw = shared_l1_weight, shared_l2_weight, shared_l1_weight_sf, shared_l2_weight_sf
    sg = shared_l1_weight_grad, shared_l2_weight_grad
    if meta.shared:
        width = _shared(b, sw, sg)
        if shared_gate_up_out is not None:
            check(shared_gate_up_out, (n, 2*width), torch.bfloat16, dev, "shared_gate_up_out")
    elif any(t is not None for t in sw + sg):
        raise ValueError("shared branch was disabled in forward")
    outputs = (x_grad, prob_grad, w1_grad, w2_grad, *sg)
    views = (y_grad, b.x, b.storage, meta.routes, meta.row_prob, gate_up_out, shared_gate_up_out, *sw)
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
    limit = struct.unpack("I", struct.pack("f", meta.activation_clamp))[0]

    with torch.npu.device(dev):
        q = _Queue(b)
        if timer:
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            start.record()
        if not accumulate_weight_grad:
            occupied = {e.slot for e in meta.experts}
            for slot in range(cfg.local):
                if slot not in occupied:
                    w1_grad[slot].zero_()
                    w2_grad[slot].zero_()
            if not n:
                for grad in sg:
                    if grad is not None:
                        grad.zero_()

        base = b.peers[b.rank]
        # Before the first fence all source rows are immutable and return slots
        # are initialized. No rank may issue GET or A5/A7 before this point.
        if n:
            q.submit(vec=(6, base + cfg.dx, base + cfg.dp, n * cfg.topk, h))
        pair = (1, b.x, y_grad, base + cfg.pair, n, h, cfg.pair_pitch) if n else ()
        for src, dst in meta.weight_puts:
            q.submit(vec=pair, comm=_window(src, dst, cfg.stride))
            pair = ()
        q.submit(vec=pair)
        if len(b.peers) > 1:
            q.flush()
            b.barrier()

        # A12(i+1) runs on AIV0 while AIC computes C3(i). Two alternating
        # buffers cover all experts, with no per-expert capacity handshake.
        buffers = [q.allocate(max(e.rows for e in meta.experts), cfg.pair_pitch, dtype=torch.uint8)
                   for _ in range(min(2, len(meta.experts)))]

        def get(idx):
            if idx >= len(meta.experts):
                return ()
            e = meta.experts[idx]
            return (2, None, buffers[idx % 2], meta.routes[e.begin:], cfg.pair_pitch, e.rows)

        shared_dx = None
        if meta.shared and n:
            shared_dx = _expert(q, n, sw, sg, shared_gate_up_out, limit, accumulate=accumulate_weight_grad,
                                prefetch=get(0))
        elif meta.experts:
            q.submit(comm=get(0))
        for idx, e in enumerate(meta.experts):
            s = e.slot
            rows = slice(e.begin, e.begin + e.rows)
            weights = b.w1[s], b.w2[s], b.scale_1[s], b.scale_2[s]
            grads = (w1_grad[s], w2_grad[s]) if s < cfg.local else (None, None)
            gate = None if gate_up_out is None else gate_up_out[rows]
            _expert(q, e.rows, weights, grads, gate, limit, routes=meta.routes[rows], prob=meta.row_prob[rows],
                    remote=e.remote_grad, accumulate=accumulate_weight_grad,
                    received=buffers[idx % 2], prefetch=get(idx + 1))
        b.barrier()
        if n:
            q.submit(vec=(4, base + cfg.dx, base + cfg.dp, shared_dx, x_grad, prob_grad, n, h, cfg.topk))
        for slot, offset in meta.grad_inputs:
            q.submit(vec=_add(w1_grad[slot], base + offset))
            q.submit(vec=_add(w2_grad[slot], base + offset + h * 2 * mid * 4))
        q.flush()
        for out in outputs:
            if out is not None:
                torch.autograd.graph.increment_version(out)
        if timer:
            end.record()
            return start, end
