"""Forward-owned views and saved routing for MegaMoEGrad on Ascend 950."""
import ctypes as ct
from dataclasses import dataclass
from math import isfinite
from operator import index

import torch


def align(n, a=512):
    return (n + a - 1) // a * a


def check(x, shape, dtype, device, name):
    if not (isinstance(x, torch.Tensor) and x.device == device and x.dtype == dtype
            and tuple(x.shape) == tuple(shape) and x.is_contiguous()):
        raise ValueError(f"{name} must be contiguous {dtype} {tuple(shape)} on {device}")
    if x.numel() and x.data_ptr() % 32:
        raise ValueError(f"{name} must start on a 32-byte boundary")


@dataclass(frozen=True)
class Layout:
    """All offsets and strides are bytes. Each peer uses the same layout."""
    h: int
    i: int
    local: int
    capacity: int
    topk: int
    replica_returns: int = 0

    def __post_init__(self):
        if any(type(d) is not int or d <= 0 for d in (self.h, self.i, self.local, self.capacity, self.topk)):
            raise ValueError("positive integer dimensions required")
        if self.h % 256 or self.i % 256:
            raise ValueError("H and I must be multiples of 256")
        if self.topk > 32:
            raise ValueError("V4 UB supports up to 32 routes per token")
        if type(self.replica_returns) is not int or self.replica_returns < 0:
            raise ValueError("invalid number of A68 receive slots")
        if self.capacity * self.h >= 2**32 or 2 * self.h * self.i >= 2**32 or self.size >= 2**63:
            raise OverflowError("layout exceeds kernel indexing range")

    @property
    def fields(self):
        n = self.h * self.i
        return (2 * n, n, 2 * n // 32, n // 32)

    @property
    def stride(self):
        return sum(map(align, self.fields))

    @property
    def pair_pitch(self):
        return align(2 * (self.h + self.h // 32), 32)

    @property
    def pair(self):
        return 2 * self.local * self.stride

    @property
    def dx(self):
        return self.pair + align(self.capacity * self.pair_pitch)

    @property
    def dp(self):
        return self.dx + align(self.capacity * self.topk * self.h * 4)

    @property
    def dw(self):
        return self.dp + align(self.capacity * self.topk * 32)

    @property
    def grad_stride(self):
        return 3 * self.h * self.i * 4

    @property
    def size(self):
        return self.dw + self.replica_returns * self.grad_stride


class SymBuffer:
    """One live microbatch. Peers are local mappings, never another process's raw pointers."""

    def __init__(self, layout, storage, x, indices, prob, *, rank=0, peers=None, fence=None, cores=0):
        self.layout, self.storage = layout, storage
        self.x, self.indices, self.prob = x, indices, prob
        self.rank, self.cores, self.fence = index(rank), index(cores), fence
        self.device = dev = storage.device
        if dev.type != "npu" or self.cores < 0:
            raise ValueError("expected an NPU allocation and nonnegative core count")
        check(storage, (layout.size,), torch.uint8, dev, "storage")
        check(x, (layout.capacity, layout.h), torch.bfloat16, dev, "x")
        check(indices, (layout.capacity, layout.topk), torch.int32, dev, "indices")
        check(prob, indices.shape, torch.float32, dev, "prob")
        self.peers = tuple(map(index, peers)) if peers is not None else (storage.data_ptr(),)
        if not 0 <= self.rank < len(self.peers) or self.peers[self.rank] != storage.data_ptr():
            raise ValueError("local peer must be storage.data_ptr()")
        if any(p <= 0 or p % 512 or p + layout.size >= 2**63 for p in self.peers):
            raise ValueError("invalid mapped peer window or alignment")
        addresses = sorted(self.peers)
        if any(b - a < layout.size for a, b in zip(addresses, addresses[1:])):
            raise ValueError("overlapping peer windows")
        if len(self.peers) > 1 and not callable(fence):
            raise ValueError("multi-rank calls require a stream-ordered peer fence")
        h, i = layout.h, layout.i
        offset = 0
        for name, size, shape in zip(("w1", "w2", "scale_1", "scale_2"), layout.fields,
                                     ((h, 2*i), (i, h), (h//32, 2*i), (i//32, h))):
            view = storage[offset:].as_strided((2*layout.local, *shape), (layout.stride, shape[1], 1))
            setattr(self, name, view)
            offset += align(size)

    @classmethod
    def from_shmem(cls, layout, storage, x, indices, prob, *, lib, rank, world, cores=0):
        """Use an already active MTE SHMEM instance and its symmetric tensor.
        lib is the ctypes handle of the SAME instance used for the allocation.
        """
        resolve = lib.aclshmem_ptr
        resolve.argtypes, resolve.restype = (ct.c_void_p, ct.c_int32), ct.c_void_p
        barrier = lib.aclshmemx_barrier_all_on_stream
        barrier.argtypes, barrier.restype = (ct.c_void_p,), None
        peers = [resolve(storage.data_ptr(), i) for i in range(world)]
        if not all(peers):
            raise ValueError("all peer regions must be directly MTE-addressable")

        def fence():
            barrier(torch.npu.current_stream(storage.device).npu_stream)

        return cls(layout, storage, x, indices, prob, rank=rank, peers=peers, fence=fence, cores=cores)

    def barrier(self):
        if len(self.peers) > 1:
            self.fence()


@dataclass(frozen=True)
class Expert:
    slot: int
    begin: int
    rows: int
    remote_grad: int = 0


@dataclass(frozen=True)
class SavedMetadata:
    buffer: SymBuffer
    num_tokens: int
    experts: tuple
    routes: torch.Tensor
    row_prob: torch.Tensor
    weight_puts: tuple
    grad_inputs: tuple
    activation_clamp: float
    shared: bool
    save_gate: bool
    save_shared_gate: bool
    versions: tuple


def save_metadata(symbuffer, rows_by_slot, *, num_tokens=None, row_prob=None, planned_input=None,
                  active_replicas=None, activation_clamp=None, shared=False, save_gate=False,
                  save_shared_gate=False):
    """Called by forward. rows_by_slot[slot] lists (source, token, topk_slot)
    in exactly the order used for gate_up_out. No padding rows are listed.
    planned_input and active_replicas are identical host [R,L] tables on all ranks.
    """
    b = symbuffer
    cfg, rank, world = b.layout, b.rank, len(b.peers)
    local = cfg.local
    n = cfg.capacity if num_tokens is None else index(num_tokens)
    if not 0 <= n <= cfg.capacity or len(rows_by_slot) != 2 * local:
        raise ValueError("invalid token count or slot table")
    if activation_clamp is not None and (not isfinite(activation_clamp) or activation_clamp <= 0):
        raise ValueError("activation_clamp must be positive and finite")
    if save_shared_gate and not shared:
        raise ValueError("shared_gate_up_out needs shared weights")
    if planned_input is None and active_replicas is None:
        planned_input = [[-1] * local] * world
        active_replicas = [[False] * local] * world
    for table in (planned_input, active_replicas):
        if table is None or len(table) != world or any(len(row) != local for row in table):
            raise ValueError("need planned_input and active_replicas of shape [R,L]")

    # Stable destination/column order gives each active replica a unique
    # A68 receive slot at W. Inactive replicas consume neither bytes nor credits.
    counts = [0] * world
    sends, receives, targets = [], [], {}
    for d, plan in enumerate(planned_input):
        seen = set()
        for j, value in enumerate(plan):
            g = index(value)
            if g < -1 or g >= local * world or (g >= 0 and (g in seen or g // local == d)):
                raise ValueError("invalid replica owner")
            seen.add(g)
            if not active_replicas[d][j]:
                continue
            if g < 0:
                raise ValueError("active replica has no weight")
            w, home = divmod(g, local)
            if counts[w] >= cfg.replica_returns:
                raise ValueError("insufficient A68 capacity")
            offset = cfg.dw + counts[w] * cfg.grad_stride
            counts[w] += 1
            slot = local + j
            if w == rank:
                sends.append((b.peers[w] + home * cfg.stride, b.peers[d] + slot * cfg.stride))
                receives.append((home, offset))
            if d == rank:
                targets[slot] = b.peers[w] + offset

    experts, addresses, flat, used = [], [], [], set()
    for slot, rows in enumerate(rows_by_slot):
        if slot >= local and bool(len(rows)) != (slot in targets):
            raise ValueError("replica activity does not match actual rows")
        if not len(rows):
            continue
        if len(rows) * max(cfg.h, 2 * cfg.i) >= 2**32:
            raise OverflowError("too many rows in one slot")
        experts.append(Expert(slot, len(addresses), len(rows), targets.get(slot, 0)))
        for row in rows:
            src, t, k = map(index, row)
            if not (0 <= src < world and 0 <= t < (n if src == rank else cfg.capacity) and 0 <= k < cfg.topk):
                raise ValueError("route out of bounds")
            if (src, t, k) in used:
                raise ValueError("duplicate return route")
            used.add((src, t, k))
            base, route = b.peers[src], t * cfg.topk + k
            addresses.append((base + cfg.pair + t * cfg.pair_pitch,
                              base + cfg.dx + route * cfg.h * 4, base + cfg.dp + route * 32))
            flat.append(route)
    routes = torch.tensor(addresses, dtype=torch.int64, device=b.device).reshape(-1, 3)
    if row_prob is None:
        if world > 1 and flat:
            raise ValueError("save the forward-dispatched P in expert row order")
        ids = torch.tensor(flat, dtype=torch.int64, device=b.device)
        row_prob = b.prob.flatten().index_select(0, ids)
    check(row_prob, (len(flat),), torch.float32, b.device, "row_prob")
    views = (b.x, b.storage, row_prob, routes)
    return SavedMetadata(b, n, tuple(experts), routes, row_prob, tuple(sends), tuple(receives),
                         activation_clamp or float("inf"), shared, save_gate, save_shared_gate,
                         tuple((v, v._version) for v in views))
