"""Collective device check. The caller supplies a fresh mapped test allocation per rank."""

from math import gcd

import torch

from experiments.megamoegrad import Layout, SymBuffer, save_metadata
from experiments.megamoegrad.metadata import MAX_RANKS
from .device_cases import DeviceCase, error_metrics, expect_pipeline

H, FFN, P, L, T, K = 3584, 1792, 32, 8, 4096, 8
LAYOUT = Layout(H, FFN, L, T, K, replica_returns=L)


def forward_fixture(rank, tails=False, world=P, cfg=LAYOUT):
    """One row per (token, lane) on each worker, with one remote copy of every expert."""
    n, k, local = cfg.capacity, cfg.topk, cfg.local
    if not 2 <= world <= MAX_RANKS or not 0 <= rank < world:
        raise ValueError("expected a valid rank in a multi-rank EP group")
    if k > world * local or n * k < 2 * local:
        raise ValueError("need distinct TopK experts and at least one row per physical slot")

    # Column j is a permutation of owners with no fixed points. At EP2 all
    # columns come from the other rank. At EP32/L8 the offsets are 8..15.
    j = torch.arange(local)
    distance = 1 + (local - 1 + j) % (world - 1)
    plan = ((torch.arange(world)[:, None] - distance) % world) * local + j
    t = torch.arange(n).repeat_interleave(k)
    lane = torch.arange(k).repeat(n)
    if n >= 2 * local:
        # Once the destinations wrap, move to the next expert. Distinct
        # groups of lanes therefore always address distinct expert indices.
        chunk = gcd(world, n // (2 * local))
        base = t // chunk % (2 * local)
        if tails:
            first = (base.view(n, k)[:, 0] == 0).nonzero().flatten()
            moved = min(len(first) - 1, (k + world - 1) // world)
            base.view(n, k)[first[:moved]] += 1
        slot = (base + lane // world) % (2 * local)
        offset = t + lane
    else:
        # Short sequences need multiple physical slots per token even if
        # there are more ranks than lanes. Assign owners before replication.
        position = (lane + t) % k
        slot = (t * k + position) % (2 * local)
        if tails:
            home = (slot == 0).nonzero().flatten()
            slot[home[1 : k + 1]] = local
        offset = t + position % local + position // local + (slot >= local) * distance[slot % local]

    src = (rank - offset) % world
    order = torch.argsort(slot * world + (rank - src) % world, stable=True)
    rows = torch.stack((slot, src, t, lane), 1)[order].int()
    dst = (rank + offset) % world
    ids = torch.where(slot < local, dst * local + slot, plan[dst, slot % local]).view(n, k).int()
    return rows, ids, plan.int()


def probabilities(cfg):
    # Use powers of two so the closed form remains exact after MX rounding.
    k = cfg.topk
    denom = 1 << (k - 1).bit_length()
    prob = torch.full((cfg.capacity, k), 1 / denom)
    if k > 1:
        prob[:, 0] = 0
        prob[:, 1 : 2 + denom - k] *= 2
    return prob


def gain_exponent(owner, slot):
    # Vary gains both across an owner's local slots and across replicas
    # on the same compute rank (whose owners decrease with the slot).
    return (owner + 2 * slot + slot // 2) % 4


def prepare_ep32(storage, peers, rank, tails=False, cfg=LAYOUT):
    dev = storage.device
    h, mid, n, local = cfg.h, cfg.i, cfg.capacity, cfg.local
    rows, ids, plan = forward_fixture(rank, tails, len(peers), cfg)
    x = torch.ones(n, h, dtype=torch.bfloat16, device=dev)
    prob = probabilities(cfg)
    # All ranks have identical physical slot sizes, independent of the EP size.
    pipelined = expect_pipeline(cfg, [rows])
    buf = SymBuffer(cfg, storage, x, ids.to(dev), prob.to(dev), rank=rank, peers=peers, cores=32 if pipelined else 0)
    # One unit per W1 column and W2 row gives gate=up=1 for rectangular shapes too.
    w1 = torch.zeros(h, 2 * mid)
    cols = torch.arange(2 * mid)
    w1[cols % h, cols] = 1
    w2 = w1[:, :mid].T.contiguous()
    for dst, weight in ((buf.w1, w1), (buf.w2, w2)):
        raw = weight.to(torch.float8_e4m3fn).view(torch.uint8).to(dev)
        for j in range(local):
            dst[j].copy_(raw)
    for j in range(local):
        buf.scale_2[j].fill_(127 + gain_exponent(rank, j))
    buf.scale_1[:local].fill_(127)
    gate = torch.ones(len(rows), 2 * mid, dtype=torch.bfloat16, device=dev)
    slot, _, token, lane = rows.long().T
    row_prob = prob[token, lane]
    meta = save_metadata(
        buf,
        rows.to(dev),
        row_prob=row_prob.to(dev),
        planned_input=plan.to(dev),
        shared=True,
        save_gate=True,
        save_shared_gate=True,
    )
    inputs = dict(
        gate_up_out=gate,
        shared_gate_up_out=gate[:n],
        shared_l1_weight=w1.bfloat16().to(dev),
        shared_l2_weight=w2.bfloat16().to(dev),
    )

    # All workers have the same physical slot masses. Each owner receives
    # exactly one remote partial for each local column of the plan.
    mass = torch.bincount(slot, weights=row_prob, minlength=2 * local).view(2, local).sum(0)
    gain = 2.0 ** gain_exponent(ids // local, ids % local)
    home_gain = 2.0 ** gain_exponent(rank, torch.arange(local))
    dx_unit = w1[:, :mid].sum(1) * (15 / 16) + w1[:, mid:].sum(1) * (3 / 4)
    dx_gold = ((1 + (prob * gain).sum(1, keepdim=True)) * dx_unit).bfloat16()

    def check(out, accumulate):
        offset = int(accumulate)
        dp = gain * mid * torch.sigmoid(torch.tensor(1.0))
        torch.testing.assert_close(out["dp"].cpu(), dp, rtol=1e-5, atol=1e-5)
        # With gate=up=1 the MX-rounded derivatives are 15/16 and 3/4.
        torch.testing.assert_close(out["dx"].cpu(), dx_gold, rtol=0, atol=0)
        for j, value in enumerate((15 / 16, 3 / 4)):
            cols = slice(j * mid, (j + 1) * mid)
            target = (mass * home_gain * value + offset).to(dev)
            if not (out["dw1"][:, :, cols] == target[:, None, None]).all().item():
                raise AssertionError(f"rank={rank} dW1 half {j} differs from analytical result")
            if not (out["shared_dw1"][:, cols] == n * value + offset).all().item():
                raise AssertionError(f"rank={rank} shared dW1 half {j} differs from analytical result")
        target = (mass * 0.75 + offset).to(dev)
        if not (out["dw2"] == target[:, None, None]).all().item():
            raise AssertionError(f"rank={rank} dW2 differs from analytical result")
        if not (out["shared_dw2"] == n * 0.75 + offset).all().item():
            raise AssertionError(f"rank={rank} shared dW2 differs from analytical result")
        return {
            name: error_metrics(name, value, dp) if name == "dp" else dict(max_abs=0, rel_l2=0)
            for name, value in out.items()
        }

    return DeviceCase(meta, x, inputs, check, pipelined=pipelined)


def check_ep32(storage, peers, rank, barrier, *, tails=False, cfg=LAYOUT):
    """Call on all participating ranks with dedicated storage of cfg.size bytes."""
    storage[:512].zero_()
    return prepare_ep32(storage, peers, rank, tails, cfg).validate(barrier)
