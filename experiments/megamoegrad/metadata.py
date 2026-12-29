"""Tensor and storage contracts. Forward tensors stay resident on the NPU."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from math import isfinite
from operator import index

import torch

MAX_RANKS = 64


def check(x, shape, dtype, device, name):
    if not (isinstance(x, torch.Tensor) and x.device == device and x.dtype == dtype
            and tuple(x.shape) == tuple(shape) and x.is_contiguous()):
        raise ValueError(f"{name} must be contiguous {dtype} {tuple(shape)} on {device}")
    if x.numel() and x.data_ptr() % 32:
        raise ValueError(f"{name} must start on a 32-byte boundary")


@dataclass(frozen=True)
class Layout:
    """Static capacities shared by the forward and backward operators."""
    h: int
    i: int
    local: int
    capacity: int
    topk: int
    replica_returns: int = 0

    def __post_init__(self):
        if any(type(d) is not int or not 0 < d < 2**31
               for d in (self.h, self.i, self.local, self.capacity, self.topk)):
            raise ValueError("positive int32 dimensions required")
        if self.h % 256 or self.i % 256 or self.topk > 32:
            raise ValueError("H and I must be multiples of 256, TopK must be <=32")
        if type(self.replica_returns) is not int or not 0 <= self.replica_returns < 2**30:
            raise ValueError("invalid number of A68 receive slots")
        if (self.capacity * self.h >= 2**32 or 2 * self.h * self.i >= 2**32
                or self.local >= 2**24 or self.size >= 2**63):
            raise OverflowError("layout exceeds kernel indexing range")

    @property
    def size(self):
        # Capacity only. The kernel assigns every dynamic region and control slot.
        n = self.h * self.i
        weights = 2 * self.local * (3 * n * 33 // 32)
        pair = self.capacity * (2 * self.h * 33 // 32 + 31)
        returns = self.capacity * self.topk * (4 * self.h + 32)
        replicas = self.replica_returns * 12 * n
        control = 1024 + (6 * self.local + 1 + self.replica_returns) * 4 + 31
        return ((weights + pair + returns + replicas + control + 511) // 512 + 6) * 512


class SymBuffer:
    """An existing symmetric allocation. For EP>1 initialize the first
    512 bytes to zero once, collectively, before the first use of the window.
    """

    def __init__(self, layout, storage, x, indices, prob, *, rank=0, peers=None, cores=0):
        self.layout, self.storage = layout, storage
        self.x, self.indices, self.prob = x, indices, prob
        self.rank, self.cores = index(rank), index(cores)
        self.device = dev = storage.device
        if dev.type != "npu" or self.cores < 0:
            raise ValueError("expected an NPU allocation and nonnegative core count")
        registration = getattr(storage, "_usr001_window", None)
        length = layout.size if registration is None else registration[2]
        if length < layout.size or (registration is not None and registration[0] != storage.data_ptr()):
            raise ValueError("invalid registered storage extent")
        check(storage, (length,), torch.uint8, dev, "storage")
        check(x, (layout.capacity, layout.h), torch.bfloat16, dev, "x")
        check(indices, (layout.capacity, layout.topk), torch.int32, dev, "indices")
        check(prob, indices.shape, torch.float32, dev, "prob")
        self.peers = tuple(map(index, peers)) if peers is not None else (storage.data_ptr(),)
        if not 0 <= self.rank < len(self.peers) <= MAX_RANKS or self.peers[self.rank] != storage.data_ptr():
            raise ValueError("need 1..64 mapped windows including the local allocation")
        if any(p <= 0 or p % 512 or p + length >= 2**63 for p in self.peers):
            raise ValueError("invalid mapped peer window or alignment")
        addresses = sorted(self.peers)
        if any(b - a < length for a, b in zip(addresses, addresses[1:])):
            raise ValueError("overlapping peer windows")

        # Fixed forward input views only. Backward receives the base address.
        self.status = storage[512:516].view(torch.int32)
        self.used_pipeline = storage[672:676].view(torch.int32)
        self.used_token256 = self.used_pipeline  # Compatibility with existing status readers.
        h, i = layout.h, layout.i
        stride = 3*h*i*33//32
        weights = storage[1024:1024 + 2*layout.local*stride].view(2*layout.local, stride)
        self.w1 = weights[:, :2*h*i].view(-1, h, 2*i)
        self.w2 = weights[:, 2*h*i:3*h*i].view(-1, i, h)
        self.scale_1 = weights[:, 3*h*i:3*h*i + 2*h*i//32].view(-1, h//32, 2*i)
        self.scale_2 = weights[:, 3*h*i + 2*h*i//32:].view(-1, i//32, h)

    @classmethod
    def from_shmem(cls, layout, storage, x, indices, prob, *, lib, rank, world, cores=0):
        """Resolve the transport's peer mappings once at allocation time."""
        resolve = lib.aclshmem_ptr
        resolve.argtypes, resolve.restype = (ct.c_void_p, ct.c_int32), ct.c_void_p
        peers = [resolve(storage.data_ptr(), i) for i in range(world)]
        if not all(peers):
            raise ValueError("all peer regions must be directly MTE-addressable")
        return cls(layout, storage, x, indices, prob, rank=rank, peers=peers, cores=cores)


@dataclass(frozen=True)
class SavedMetadata:
    buffer: SymBuffer
    num_tokens: int
    rows: torch.Tensor
    row_prob: torch.Tensor | None
    planned_input: torch.Tensor | None
    activation_clamp: float
    shared: bool
    save_gate: bool
    save_shared_gate: bool
    versions: tuple


def save_metadata(symbuffer, rows, *, num_tokens=None, row_prob=None, planned_input=None,
                  activation_clamp=None, shared=False, save_gate=False, save_shared_gate=False):
    """Bind forward outputs without reading, sorting, copying or transforming them.

    rows: device int32[M,4] in forward expert order (slot, source, token, lane).
    row_prob: forward-dispatched float32[M]. Optional for a single rank.
    planned_input: device int32[R,L] from forward, -1 marks an unused replica.
    """
    b = symbuffer
    cfg, world = b.layout, len(b.peers)
    if isinstance(num_tokens, torch.Tensor) or isinstance(activation_clamp, torch.Tensor):
        raise TypeError("token count and clamp are scalar forward configuration")
    n = cfg.capacity if num_tokens is None else index(num_tokens)
    if not 0 <= n <= cfg.capacity:
        raise ValueError("invalid token count")
    if activation_clamp is not None and (not isfinite(activation_clamp) or activation_clamp <= 0):
        raise ValueError("activation_clamp must be positive and finite")
    if save_shared_gate and not shared:
        raise ValueError("shared_gate_up_out needs shared weights")
    if not isinstance(rows, torch.Tensor) or rows.ndim != 2 or rows.shape[0] >= 2**31:
        raise ValueError("expected the forward NPU row tensor [M,4]")
    check(rows, (rows.shape[0], 4), torch.int32, b.device, "rows")
    if row_prob is not None or (world > 1 and rows.shape[0]):
        check(row_prob, (rows.shape[0],), torch.float32, b.device, "row_prob")
    if planned_input is not None:
        check(planned_input, (world, cfg.local), torch.int32, b.device, "planned_input")
    views = (b.x, b.storage, b.prob, rows, row_prob, planned_input)
    return SavedMetadata(b, n, rows, row_prob, planned_input, activation_clamp or float("inf"),
                         shared, save_gate, save_shared_gate,
                         tuple((v, v._version) for v in views if v is not None))
