"""Collective device check. The caller supplies a fresh mapped test allocation per rank."""
import torch

from experiments.megamoegrad import Layout, SymBuffer, megamoe_backward, save_metadata

H, I, P, L, T, K = 3584, 1792, 32, 8, 4096, 8
LAYOUT = Layout(H, I, L, T, K, replica_returns=L)


def forward_fixture(rank):
    """Generate the report's cyclic route as a stand-in for saved forward tensors."""
    t = torch.arange(T).repeat_interleave(K)
    lane = torch.arange(K).repeat(T)
    slot = t // P % (2 * L)
    src = (rank - t - lane) % P
    order = torch.argsort(slot * P + (rank - src) % P, stable=True)
    rows = torch.stack((slot, src, t, lane), 1)[order].int()
    dst = (rank + t + lane) % P
    owner = torch.where(slot < L, dst, (dst - slot) % P)
    ids = (owner * L + slot % L).view(T, K).int()
    j = torch.arange(L)
    plan = (((torch.arange(P)[:, None] - L - j) % P) * L + j).int()
    return rows, ids, plan


def check_ep32(storage, peers, rank, barrier):
    """Call on all 32 ranks with dedicated storage of LAYOUT.size bytes."""
    assert len(peers) == P
    dev = storage.device
    rows, ids, plan = forward_fixture(rank)
    x = torch.ones(T, H, dtype=torch.bfloat16, device=dev)
    prob = torch.full((T, K), 1 / K, dtype=torch.float32, device=dev)
    buf = SymBuffer(LAYOUT, storage, x, ids.to(dev), prob, rank=rank, peers=peers, cores=P)
    storage[:512].zero_()
    # W1 is identity. W2 projects onto the first I columns with an
    # owner-dependent gain so a swapped replica changes both dP and dW1.
    eye = torch.eye(H)
    one = eye.to(torch.float8_e4m3fn).view(torch.uint8).to(dev)
    for j in range(L):
        buf.w1[j].copy_(one)
        buf.w2[j].copy_(one[:I])
    buf.scale_1[:L].fill_(127)
    buf.scale_2[:L].fill_(127 + rank % 2)
    shared = eye.bfloat16().to(dev)
    gate = torch.ones(T * K, 2 * I, dtype=torch.bfloat16, device=dev)
    meta = save_metadata(buf, rows.to(dev), row_prob=prob.flatten().clone(), planned_input=plan.to(dev),
                         shared=True, save_gate=True, save_shared_gate=True)
    torch.npu.synchronize()
    barrier()

    def run(accumulate):
        def grad(*shape):
            return torch.full(shape, 1.0 if accumulate else float("nan"), dtype=torch.float32, device=dev)

        dx, dp = torch.full_like(x, float("nan")), grad(T, K)
        dw1, dw2 = grad(L, H, 2 * I), grad(L, I, H)
        sw1, sw2 = grad(H, 2 * I), grad(I, H)
        megamoe_backward(buf, x, dx, dp, dw1, dw2, meta, gate_up_out=gate, shared_gate_up_out=x,
                         shared_l1_weight=shared, shared_l2_weight=shared[:I],
                         shared_l1_weight_grad=sw1, shared_l2_weight_grad=sw2, accumulate_weight_grad=accumulate)
        assert buf.status.item() == 0 and buf.used_token256.item() == 1
        return dx, dp, dw1, dw2, sw1, sw2

    # At gate=up=1 the MX-rounded activation and gate derivative are
    # exactly 3/4 and 15/16. Every logical expert has 4096 contributions.
    gain = (1 + ids // L % 2).float()
    for accumulate in (False, True):
        ref = run(accumulate)
        again = run(accumulate)
        for a, b in zip(ref, again):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        dx, dp, dw1, dw2, sw1, sw2 = ref
        torch.testing.assert_close(dp.cpu(), gain * I * torch.sigmoid(torch.tensor(1.0)), rtol=1e-5, atol=1e-5)
        for j, value in enumerate((15 / 16, 3 / 4)):
            cols = slice(j * I, (j + 1) * I)
            gold = (1 + gain.sum(1, keepdim=True) / K) * value
            assert torch.equal(dx[:, cols].cpu(), gold.bfloat16().expand(T, I))
            assert (dw1[:, :, cols] == T * (1 + rank % 2) * value / K + int(accumulate)).all().item()
            assert (sw1[:, cols] == T * value + int(accumulate)).all().item()
        assert (dw2 == T * 0.75 / K + int(accumulate)).all().item()
        assert (sw2 == T * 0.75 + int(accumulate)).all().item()
