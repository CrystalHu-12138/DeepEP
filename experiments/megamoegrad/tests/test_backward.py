"""950 DT numerical checks. Build the library before running pytest."""
import pytest
import torch

pytest.importorskip("torch_npu")
from experiments.megamoegrad import Layout, SymBuffer, megamoe_backward, save_metadata

pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="requires a 950 DT device")
H, I, K, L = 256, 256, 2, 3


def mx(x):
    """Independent CPU E4M3FN round trip along the last dimension."""
    width = x.shape[-1]
    groups = torch.nn.functional.pad(x.float(), (0, -width % 32)).unflatten(-1, (-1, 32))
    amax = groups.abs().amax(-1, keepdim=True)
    sf = torch.where(amax == 0, 1.0, 2.0 ** torch.ceil(torch.log2(amax / 448)))
    return ((groups / sf).to(torch.float8_e4m3fn).float() * sf).flatten(-2)[..., :width]


def ref(x, dy, w1, w2, p, gate=None, shared=False):
    xh, d = mx(x), mx(dy)
    if gate is None:
        gate = (xh @ w1).bfloat16()
    g, v = gate.float().chunk(2, -1)
    gc, vc = g.clamp(max=1), v.clamp(-1, 1)
    a = torch.nn.functional.silu(gc) * vc
    du = d @ mx(w2).T
    dp = (du * a).sum(-1)
    sig = gc.sigmoid()
    dg = du * p * vc * sig * (1 + gc * (1 - sig)) * (g <= 1)
    dv = du * p * torch.nn.functional.silu(gc) * (v.abs() <= 1)
    z = torch.cat((dg, dv), -1)
    dx = mx(z) @ mx(w1).T
    dw1 = mx((x if shared else xh).T) @ mx(z.T).T
    dw2 = mx((p * a).T) @ mx(d.T).T
    return dx, dp, dw1, dw2


def weights(buf, slot):
    out = []
    for w, sf in ((buf.w1[slot], buf.scale_1[slot]), (buf.w2[slot], buf.scale_2[slot])):
        data = torch.randint(-3, 4, w.shape).to(torch.float8_e4m3fn)
        exp = torch.randint(-7, -3, sf.shape)
        w.copy_(data.view(torch.uint8))
        sf.copy_((exp + 127).byte())
        out.append(data.float() * (2.0 ** exp.repeat_interleave(32, 0)))
    return out


@pytest.mark.parametrize("n,saved,shared,cores", [(3, True, False, 1), (129, False, True, 0), (513, False, True, 0)])
def test_routed(n, saved, shared, cores):
    torch.manual_seed(19)
    dev = torch.device("npu")
    layout = Layout(H, I, L, n, K)
    x, dy = (torch.randn(n, H).bfloat16() for _ in range(2))
    ids = torch.tensor([[0, 1]] * n, dtype=torch.int32)
    ids[0, 1] = -1
    p = torch.rand(n, K)
    p[0, 0] = 0
    buf = SymBuffer(layout, torch.empty(layout.size, dtype=torch.uint8, device=dev),
                    x.to(dev), ids.to(dev), p.to(dev), cores=cores)
    rows = [[(0, t, j) for t in reversed(range(j, n))] for j in range(K)] + [[] for _ in range(2*L-K)]
    dx, dp = torch.zeros(n, H), torch.zeros(n, K)
    dw1, dw2 = torch.zeros(L, H, 2*I), torch.zeros(L, I, H)
    gates = []
    for j in range(K):
        w1, w2 = weights(buf, j)
        tok = torch.tensor([r[1] for r in rows[j]])
        gate = None
        if saved:
            gate = torch.randn(len(tok), 2*I).bfloat16()
            gate[:, :2], gate[:, I:I+2] = 1, -1
            gates.append(gate)
        xj, pj, dw1[j], dw2[j] = ref(x[tok], dy[tok], w1, w2, p[tok, j, None], gate)
        dx[tok] += xj
        dp[tok, j] = pj

    kwargs = {}
    if saved:
        kwargs["gate_up_out"] = torch.cat(gates).to(dev)
    expected = [dx, dp, dw1, dw2]
    if shared:
        w1, w2 = (torch.randint(-3, 4, shape).float() / 32 for shape in ((H, 2*I), (I, H)))
        gate = (mx(x) @ w1).bfloat16()
        local, _, grad1, _ = ref(x, dy, w1, w2, 1, gate, shared=True)
        dx += local
        expected.append(grad1)
        kwargs.update(shared_l1_weight=w1.bfloat16().to(dev), shared_l2_weight=w2.bfloat16().to(dev),
                      shared_gate_up_out=gate.to(dev))
    expected[0] = dx.bfloat16()
    # Stand-in for forward's saved device tensor. Backward never sees a Python slot list.
    row_map = torch.tensor([(s, *r) for s, group in enumerate(rows) for r in group],
                           dtype=torch.int32, device=dev)
    meta = save_metadata(buf, row_map, activation_clamp=1, shared=shared,
                         save_gate=saved, save_shared_gate=shared)
    outputs = [torch.full_like(x, 7, device=dev) for x in expected]
    if shared:
        kwargs["shared_l1_weight_grad"] = outputs[4]
    for accumulate in (False, True):
        megamoe_backward(buf, dy.to(dev), *outputs[:4], meta, accumulate_weight_grad=accumulate, **kwargs)
        assert buf.status.item() == 0
        for i, (out, target) in enumerate(zip(outputs, expected)):
            actual = out.cpu().float()
            gold = target.float() * (2 if accumulate and i >= 2 else 1)
            assert torch.isfinite(actual).all()
            assert (actual - gold).norm() <= 0.01 * gold.norm() + 1e-5
        assert outputs[1][0, 1].item() == 0
        assert not outputs[2][-1].count_nonzero().item()
        assert not outputs[3][-1].count_nonzero().item()


@pytest.mark.parametrize("raw,code", [
    ([], 0),
    ([(0, 0, 1, 0)], 1),  # token past the effective count
    ([(1, 0, 0, 0)], 2),  # unassigned replica
    ([(0, 1, 0, 0)], 1),  # invalid source rank
    ([(0, 0, 0, 0), (0, 0, 0, 0)], 8),  # duplicate destination
])
def test_device_metadata(raw, code):
    cfg = Layout(H, I, 1, 1, 1)
    dev = torch.device("npu")
    x = torch.zeros(1, H, dtype=torch.bfloat16, device=dev)
    buf = SymBuffer(cfg, torch.empty(cfg.size, dtype=torch.uint8, device=dev), x,
                    torch.zeros(1, 1, dtype=torch.int32, device=dev), torch.ones(1, 1, device=dev))
    rows = torch.tensor(raw, dtype=torch.int32, device=dev).reshape(-1, 4)
    meta = save_metadata(buf, rows)
    outputs = [torch.ones_like(x), torch.ones(1, 1, device=dev),
               torch.ones(1, H, 2*I, device=dev), torch.ones(1, I, H, device=dev)]
    megamoe_backward(buf, x, *outputs, meta)
    assert buf.status.item() == code
    if not code:
        assert all(t.count_nonzero().item() == 0 for t in outputs)
