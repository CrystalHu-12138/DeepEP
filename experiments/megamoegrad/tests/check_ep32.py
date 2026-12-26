"""Collective device check. The caller supplies a fresh mapped test allocation per rank."""

import torch

from experiments.megamoegrad import Layout, SymBuffer, save_metadata
from .device_cases import DeviceCase, error_metrics

H, FFN, P, L, T, K = 3584, 1792, 32, 8, 4096, 8
LAYOUT = Layout(H, FFN, L, T, K, replica_returns=L)


def forward_fixture(rank, tails=False):
    """Generate the report's cyclic route as a stand-in for saved forward tensors."""
    t = torch.arange(T).repeat_interleave(K)
    lane = torch.arange(K).repeat(T)
    slot = t // P % (2 * L)
    if tails:
        slot[t == 0] = 1  # two non-256-aligned home slots, no change in rank load
    src = (rank - t - lane) % P
    order = torch.argsort(slot * P + (rank - src) % P, stable=True)
    rows = torch.stack((slot, src, t, lane), 1)[order].int()
    dst = (rank + t + lane) % P
    owner = torch.where(slot < L, dst, (dst - slot) % P)
    ids = (owner * L + slot % L).view(T, K).int()
    j = torch.arange(L)
    plan = (((torch.arange(P)[:, None] - L - j) % P) * L + j).int()
    return rows, ids, plan


def gain_exponent(owner, slot):
    # Vary gains both across an owner's local slots and across replicas
    # on the same compute rank (whose owners decrease with the slot).
    return (owner + 2 * slot + slot // 2) % 4


def prepare_ep32(storage, peers, rank, tails=False):
    if len(peers) != P:
        raise ValueError("Token256 needs exactly 32 ranks")
    dev = storage.device
    rows, ids, plan = forward_fixture(rank, tails)
    x = torch.ones(T, H, dtype=torch.bfloat16, device=dev)
    # Include a zero-probability route. dP must still be returned for that lane.
    prob = torch.full((T, K), 1 / K)
    prob[:, 0], prob[:, 1] = 0, 2 / K
    buf = SymBuffer(LAYOUT, storage, x, ids.to(dev), prob.to(dev), rank=rank, peers=peers, cores=P)
    eye = torch.eye(H)
    one = eye.to(torch.float8_e4m3fn).view(torch.uint8).to(dev)
    for j in range(L):
        buf.w1[j].copy_(one)
        buf.w2[j].copy_(one[:FFN])
        buf.scale_2[j].fill_(127 + gain_exponent(rank, j))
    buf.scale_1[:L].fill_(127)
    shared = eye.bfloat16().to(dev)
    gate = torch.ones(T * K, 2 * FFN, dtype=torch.bfloat16, device=dev)
    row_prob = prob[rows[:, 2].long(), rows[:, 3].long()]
    meta = save_metadata(
        buf,
        rows.to(dev),
        row_prob=row_prob.to(dev),
        planned_input=plan.to(dev),
        shared=True,
        save_gate=True,
        save_shared_gate=True,
    )
    inputs = dict(gate_up_out=gate, shared_gate_up_out=x, shared_l1_weight=shared, shared_l2_weight=shared[:FFN])

    # Each rank sees one row for every (token, lane). Home and replica counts
    # sum to T per logical expert, except for the K rows moved from home 0 to 1.
    counts = torch.full((L,), T)
    if tails:
        counts[0] -= K
        counts[1] += K
    gain = 2.0 ** gain_exponent(ids // L, ids % L)
    home_gain = 2.0 ** gain_exponent(rank, torch.arange(L))

    def check(out, accumulate):
        offset = int(accumulate)
        dp = gain * FFN * torch.sigmoid(torch.tensor(1.0))
        torch.testing.assert_close(out["dp"].cpu(), dp, rtol=1e-5, atol=1e-5)
        # With gate=up=1 the MX-rounded derivatives are 15/16 and 3/4.
        dx = out["dx"].cpu()
        for j, value in enumerate((15 / 16, 3 / 4)):
            cols = slice(j * FFN, (j + 1) * FFN)
            gold = (1 + (prob * gain).sum(1, keepdim=True)) * value
            torch.testing.assert_close(dx[:, cols], gold.bfloat16().expand(T, FFN), rtol=0, atol=0)
            target = (counts * home_gain * value / K + offset).to(dev)
            if not (out["dw1"][:, :, cols] == target[:, None, None]).all().item():
                raise AssertionError(f"rank={rank} dW1 half {j} differs from analytical result")
            if not (out["shared_dw1"][:, cols] == T * value + offset).all().item():
                raise AssertionError(f"rank={rank} shared dW1 half {j} differs from analytical result")
        target = (counts * 0.75 / K + offset).to(dev)
        if not (out["dw2"] == target[:, None, None]).all().item():
            raise AssertionError(f"rank={rank} dW2 differs from analytical result")
        if not (out["shared_dw2"] == T * 0.75 + offset).all().item():
            raise AssertionError(f"rank={rank} shared dW2 differs from analytical result")
        return {
            name: error_metrics(name, value, dp) if name == "dp" else dict(max_abs=0, rel_l2=0)
            for name, value in out.items()
        }

    return DeviceCase(meta, x, inputs, check, tiled=True)


def check_ep32(storage, peers, rank, barrier, *, tails=False):
    """Call on all 32 ranks with dedicated storage of LAYOUT.size bytes."""
    storage[:512].zero_()
    return prepare_ep32(storage, peers, rank, tails).validate(barrier)
