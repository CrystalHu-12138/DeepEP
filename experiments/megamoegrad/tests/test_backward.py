"""950 DT numerical checks. Build the library before running pytest."""

from dataclasses import replace

import pytest
import torch

pytest.importorskip("torch_npu")
from experiments.megamoegrad import Layout, SymBuffer, allocate_timer, megamoe_backward, save_metadata
from experiments.megamoegrad.timer import BF16_WEIGHT, decode
from experiments.megamoegrad.tests.device_cases import prepare_random
from experiments.megamoegrad.tests.reference import mx, ref
from experiments.megamoegrad.tests.run_megamoegrad import parse_args

pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="requires a 950 DT device")
H, FFN, K, L = 256, 256, 2, 3


def weights(buf, slot):
    out = []
    for w, sf in ((buf.w1[slot], buf.scale_1[slot]), (buf.w2[slot], buf.scale_2[slot])):
        data = torch.randint(-3, 4, w.shape).to(torch.float8_e4m3fn)
        exp = torch.randint(-7, -3, sf.shape)
        w.copy_(data.view(torch.uint8))
        sf.copy_((exp + 127).byte())
        out.append(data.float() * (2.0 ** exp.repeat_interleave(32, 0)))
    return out


@pytest.mark.parametrize(
    "n,saved,shared,cores",
    [
        (3, True, False, 1),
        (129, False, True, 0),
        (255, False, True, 1),
        (256, True, False, 0),
        (257, False, True, 0),
        (513, False, True, 0),
    ],
)
def test_routed(n, saved, shared, cores):
    torch.manual_seed(19)
    dev = torch.device("npu")
    layout = Layout(H, FFN, L, n, K)
    x, dy = (torch.randn(n, H).bfloat16() for _ in range(2))
    ids = torch.tensor([[0, 1]] * n, dtype=torch.int32)
    ids[0, 1] = -1
    p = torch.rand(n, K)
    p[0, 0] = 0
    buf = SymBuffer(
        layout, torch.empty(layout.size, dtype=torch.uint8, device=dev), x.to(dev), ids.to(dev), p.to(dev), cores=cores
    )
    rows = [[(0, t, j) for t in reversed(range(j, n))] for j in range(K)] + [[] for _ in range(2 * L - K)]
    dx, dp = torch.zeros(n, H), torch.zeros(n, K)
    dw1, dw2 = torch.zeros(L, H, 2 * FFN), torch.zeros(L, FFN, H)
    gates = []
    for j in range(K):
        w1, w2 = weights(buf, j)
        tok = torch.tensor([r[1] for r in rows[j]])
        gate = None
        if saved:
            gate = torch.randn(len(tok), 2 * FFN).bfloat16()
            gate[:, :2], gate[:, FFN : FFN + 2] = 1, -1
            gates.append(gate)
        xj, pj, dw1[j], dw2[j] = ref(x[tok], dy[tok], w1, w2, p[tok, j, None], gate)
        dx[tok] += xj
        dp[tok, j] = pj

    kwargs = {}
    if saved:
        kwargs["gate_up_out"] = torch.cat(gates).to(dev)
    expected = [dx, dp, dw1, dw2]
    if shared:
        w1, w2 = (torch.randint(-3, 4, shape).float() / 32 for shape in ((H, 2 * FFN), (FFN, H)))
        gate = (mx(x) @ w1).bfloat16()
        local, _, grad1, _ = ref(x, dy, w1, w2, 1, gate, shared=True)
        dx += local
        expected.append(grad1)
        kwargs.update(
            shared_l1_weight=w1.bfloat16().to(dev),
            shared_l2_weight=w2.bfloat16().to(dev),
            shared_gate_up_out=gate.to(dev),
        )
    expected[0] = dx.bfloat16()
    # Stand-in for forward's saved device tensor. Backward never sees a Python slot list.
    row_map = torch.tensor([(s, *r) for s, group in enumerate(rows) for r in group], dtype=torch.int32, device=dev)
    meta = save_metadata(buf, row_map, activation_clamp=1, shared=shared, save_gate=saved, save_shared_gate=shared)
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


@pytest.mark.parametrize(
    "raw,code",
    [
        ([], 0),
        ([(0, 0, 1, 0)], 1),  # token past the effective count
        ([(0, 0, 0, 1)], 1),  # lane past TopK
        ([(2, 0, 0, 0)], 1),  # invalid physical slot
        ([(1, 0, 0, 0)], 2),  # unassigned replica
        ([(0, 1, 0, 0)], 1),  # invalid source rank
        ([(0, 0, 0, 0), (0, 0, 0, 0)], 8),  # duplicate destination
    ],
)
def test_device_metadata(raw, code):
    cfg = Layout(H, FFN, 1, 1, 1)
    dev = torch.device("npu")
    x = torch.zeros(1, H, dtype=torch.bfloat16, device=dev)
    buf = SymBuffer(
        cfg,
        torch.empty(cfg.size, dtype=torch.uint8, device=dev),
        x,
        torch.zeros(1, 1, dtype=torch.int32, device=dev),
        torch.ones(1, 1, device=dev),
    )
    rows = torch.tensor(raw, dtype=torch.int32, device=dev).reshape(-1, 4)
    meta = save_metadata(buf, rows)
    outputs = [
        torch.ones_like(x),
        torch.ones(1, 1, device=dev),
        torch.ones(1, H, 2 * FFN, device=dev),
        torch.ones(1, FFN, H, device=dev),
    ]
    megamoe_backward(buf, x, *outputs, meta)
    assert buf.status.item() == code
    if not code:
        assert all(t.count_nonzero().item() == 0 for t in outputs)


@pytest.mark.parametrize(
    "options",
    [
        ["--shared-weight", "mx", "--save-shared-gate-up", "--swiglu-limit", "1"],
        ["--shared-weight", "mx", "--save-gmm1-output", "none"],
        ["--shared-weight", "bf16", "--save-gmm1-output", "none", "--save-shared-gate-up"],
        ["--shared-weight", "bf16", "--no-save-shared-gate-up"],
    ],
)
def test_gate_policies_and_determinism(options):
    args, cfg = parse_args(["--shared-expert", "fused", "--hidden", "512", "--seq", "33", *options], 1)
    storage = torch.zeros(cfg.size, dtype=torch.uint8, device="npu")
    case = prepare_random(cfg, 0, storage, (storage.data_ptr(),), args)
    case.validate(lambda: None)


def test_more_than_eight_local_experts():
    args, cfg = parse_args(["--seq", "41", "--expert-per-rank", "9", "--save-gmm1-output", "none"], 1)
    storage = torch.zeros(cfg.size, dtype=torch.uint8, device="npu")
    case = prepare_random(cfg, 0, storage, (storage.data_ptr(),), args)
    case.meta.buffer.cores = 3
    case.validate(lambda: None)


def test_all_dropped_shared_only():
    args, cfg = parse_args(["--shared-expert", "fused", "--seq", "17"], 1)
    storage = torch.zeros(cfg.size, dtype=torch.uint8, device="npu")
    ids = torch.full((1, cfg.capacity, cfg.topk), -1, dtype=torch.int32)
    case = prepare_random(cfg, 0, storage, (storage.data_ptr(),), args, ids)
    case.validate(lambda: None)


@pytest.mark.parametrize("accumulate", [False, True])
def test_zero_effective_tokens(accumulate):
    cfg = Layout(H, FFN, 1, 17, 1)
    dev = torch.device("npu")
    x = torch.ones(cfg.capacity, H, dtype=torch.bfloat16, device=dev)
    buf = SymBuffer(
        cfg,
        torch.zeros(cfg.size, dtype=torch.uint8, device=dev),
        x,
        torch.zeros(cfg.capacity, 1, dtype=torch.int32, device=dev),
        torch.ones(cfg.capacity, 1, device=dev),
    )
    meta = save_metadata(buf, torch.empty(0, 4, dtype=torch.int32, device=dev), num_tokens=0)
    dw1 = torch.ones(1, H, 2 * FFN, device=dev)
    dw2 = torch.ones(1, FFN, H, device=dev)
    megamoe_backward(
        buf,
        x[:0],
        torch.empty_like(x[:0]),
        torch.empty(0, 1, device=dev),
        dw1,
        dw2,
        meta,
        accumulate_weight_grad=accumulate,
    )
    assert buf.status.item() == 0
    assert all((dw == int(accumulate)).all().item() for dw in (dw1, dw2))


def test_reject_overwritten_context_policy_and_aliasing():
    args, cfg = parse_args(["--seq", "3", "--perf"], 1)
    storage = torch.zeros(cfg.size, dtype=torch.uint8, device="npu")
    case = prepare_random(cfg, 0, storage, (storage.data_ptr(),), args)
    b, out = case.meta.buffer, case.outputs(False)

    def launch(dx, **kwargs):
        megamoe_backward(b, case.dy, dx, out["dp"], out["dw1"], out["dw2"], case.meta, **kwargs)

    with pytest.raises(ValueError, match="activation policy"):
        launch(out["dx"])
    with pytest.raises(ValueError, match="overlaps"):
        launch(b.x, **case.inputs)
    with pytest.raises(ValueError, match="overlaps"):
        launch(out["dx"], timer=out["dw1"], **case.inputs)
    with pytest.raises(ValueError, match="timer"):
        launch(out["dx"], timer=allocate_timer(b, capacity=16), **case.inputs)
    case.meta.rows.zero_()
    with pytest.raises(ValueError, match="overwritten"):
        launch(out["dx"], **case.inputs)


def test_saved_activation_unbounded_clamp():
    # A finite FP32 maximum and infinity leave all finite BF16 inputs unchanged.
    args, cfg = parse_args(["--seq", "257", "--ffn", "512", "--shared-expert", "fused", "--save-shared-gate-up"], 1)
    storage = torch.zeros(cfg.size, dtype=torch.uint8, device="npu")
    case = prepare_random(cfg, 0, storage, (storage.data_ptr(),), args)
    b = case.meta.buffer
    b.cores = 3
    generic = replace(case.meta, activation_clamp=torch.finfo(torch.float32).max)
    traces = allocate_timer(b, capacity=1024, steps=2)
    outputs = [case.outputs(False), case.outputs(False)]
    for meta, out, trace in zip((generic, case.meta), outputs, traces):
        megamoe_backward(
            b,
            case.dy,
            out["dx"],
            out["dp"],
            out["dw1"],
            out["dw2"],
            meta,
            timer=trace,
            shared_l1_weight_grad=out["shared_dw1"],
            shared_l2_weight_grad=out["shared_dw2"],
            **case.inputs,
        )
    for name in outputs[0]:
        assert torch.equal(outputs[0][name].view(torch.uint8), outputs[1][name].view(torch.uint8)), name
    case.check(outputs[1], False)
    for trace in traces.cpu():
        events = decode(trace)
        for stage in ("Activation", "ActivationGrad"):
            activations = [e for e in events if e.stage == stage]
            assert {e.slot for e in activations} == {-1, *range(cfg.local)}
            assert {e.x for e in activations} == {0, 1}
            for e in activations:
                assert not e.issue
                assert e.panel_simd == (e.x == 0) and not e.saved_full


@pytest.mark.parametrize("clamp", [[], ["--swiglu-limit", "1"]])
def test_saved_activation_timer(clamp):
    args, cfg = parse_args(
        ["--seq", "257", "--ffn", "512", "--shared-expert", "fused", "--save-shared-gate-up", *clamp], 1
    )
    storage = torch.zeros(cfg.size, dtype=torch.uint8, device="npu")
    case = prepare_random(cfg, 0, storage, (storage.data_ptr(),), args)
    b = case.meta.buffer
    b.cores = 3
    out = case.outputs(False)
    raw = allocate_timer(b, capacity=1024)[0]
    megamoe_backward(
        b,
        case.dy,
        out["dx"],
        out["dp"],
        out["dw1"],
        out["dw2"],
        case.meta,
        timer=raw,
        shared_l1_weight_grad=out["shared_dw1"],
        shared_l2_weight_grad=out["shared_dw2"],
        **case.inputs,
    )
    case.check(out, False)
    events = decode(raw.cpu())
    pairs = [e for e in events if e.stage == "MakePair"]
    assert sorted(e.x for e in pairs) == list(range(2 * b.cores))
    assert all(e.panel_simd and not e.issue and e.y == 2 * b.cores for e in pairs)
    pair_end = max(e.end_cycle for e in pairs)
    for stage in ("PackW1", "PackW2"):
        weights = [e for e in events if e.stage == stage and e.slot == -1]
        assert sorted(e.core for e in weights) == list(range(b.cores))
        assert all(e.lane == "AIV1" and e.x == BF16_WEIGHT and not e.issue for e in weights)
        assert all(pair_end <= e.start_cycle for e in weights)
    for slot in (-1, *range(cfg.local)):
        for stage in ("Activation", "ActivationGrad"):
            work = [e for e in events if e.stage == stage and e.slot == slot]
            assert sorted((e.x, e.y) for e in work) == [(r, j) for r in range(2) for j in range(2)]
            assert all(not e.issue and not e.saved_full and e.panel_simd == (e.x == 0) for e in work)
            assert all(e.grad8 == (stage == "ActivationGrad" and e.x == 0) for e in work)
        grads = [e for e in events if e.stage == "ActivationGrad" and e.slot == slot]
        dots = [e for e in events if e.stage == "GradDot" and e.slot == slot]
        assert sorted((e.x, e.y) for e in dots) == ([] if slot == -1 else [(0, 0), (0, 1)])
        for e in dots:
            prev = next(g for g in grads if (g.x, g.y) == (e.x, e.y))
            assert (e.core, e.lane, e.index, e.issue) == (prev.core, "AIV1", prev.index + 1, False)
            assert prev.end_cycle <= e.start_cycle
        for stage in ("PackDyTokens", "PackXTokens"):
            tokens = [e for e in events if e.stage == stage and e.slot == slot]
            assert sorted((e.x, e.y) for e in tokens) == [(b, s) for b in range(2) for s in range(8)]
            assert all(not e.issue and e.lane == ("AIV1" if slot == -1 else "AIV0") for e in tokens)
            assert all(e.panel_simd == (slot != -1 or stage == "PackDyTokens" or e.x == 0) for e in tokens)
            assert all(pair_end <= e.start_cycle for e in tokens)


@pytest.mark.parametrize("topk", [2, 8])
def test_timer_preserves_pipeline_results(topk):
    # Correctness only. Make every output and input live through both launches.
    args, cfg = parse_args(
        ["--seq", "257", "--save-gmm1-output", "none", "--expert-per-rank", str(topk), "--topk", str(topk)], 1
    )
    storage = torch.zeros(cfg.size, dtype=torch.uint8, device="npu")
    case = prepare_random(cfg, 0, storage, (storage.data_ptr(),), args)
    b = case.meta.buffer
    b.cores = 3
    raw = allocate_timer(b, capacity=128 * topk)[0]
    normal, timed = case.outputs(False), case.outputs(False)
    for out, trace in ((normal, False), (timed, raw)):
        megamoe_backward(
            b, case.dy, out["dx"], out["dp"], out["dw1"], out["dw2"], case.meta, timer=trace, **case.inputs
        )
    for name in normal:
        assert torch.equal(normal[name].view(torch.uint8), timed[name].view(torch.uint8))
    case.check(normal, False)
    events = decode(raw.cpu())
    assert {e.path for e in events} == {"pipeline"}
    pairs = [e for e in events if e.stage == "MakePair"]
    assert sorted(e.x for e in pairs) == list(range(2 * b.cores))
    for e in pairs:
        assert e.panel_simd and not e.issue and e.slot == -2 and e.y == 2 * b.cores
        assert (e.core, e.lane) == (e.x // 2, f"AIV{e.x % 2}")
    assert {e.core for e in events if e.lane == "AIV0" and e.stage == "Metadata"} == set(range(b.cores))
    assert all(e.issue for e in events if e.lane == "AIC" and e.slot != -2)
    assert not any(
        e.saved_full or e.panel_simd or e.issue for e in events if e.stage in {"Activation", "ActivationGrad"}
    )
    assert not any(e.issue for e in events if e.stage == "GatherDp")
    combine = [e for e in events if e.stage == "Combine"]
    assert {(e.core, e.lane) for e in combine} == {(i, lane) for i in range(b.cores) for lane in ("AIV0", "AIV1")}
    assert all(e.issue == (topk != 8) and e.x == int(topk == 8) for e in combine)
    assert not any(e.issue for e in events if e.stage in {"ActivationGrad", "PutDx", "GetPair"})
    assert not any(e.stage == "GradDot" for e in events)  # Recompute performs dP inside SIMT.
    assert {"DownDgrad", "Recompute", "GateUpDgrad", "DownWgrad", "GateUpWgrad"} <= {
        e.stage for e in events if e.lane == "AIC"
    }
    assert {"GetPair", "PutDx", "PutDp", "PackX"} <= {e.stage for e in events if e.lane == "AIV0"}
    assert {"PackW2", "PackW1", "PackW1Transposed", "ActivationGrad", "GatherDp", "Combine"} <= {
        e.stage for e in events if e.lane == "AIV1"
    }
    for slot in range(cfg.local):
        for stage, stripes in (("PackUTokens", 1), ("PackZTokens", 2), ("PackZ", 2)):
            packs = [e for e in events if e.slot == slot and e.stage == stage]
            assert sorted((e.x, e.y) for e in packs) == [(b, j) for b in range(2) for j in range(stripes)]
            for e in packs:
                assert e.panel_simd == (e.x == 0)
                assert e.issue == (stage != "PackUTokens" and e.x == 1)
        for stage in ("PackDy", "PackX", "PackDyTokens", "PackXTokens"):
            packs = [e for e in events if e.slot == slot and e.stage == stage]
            assert all(e.lane == "AIV0" and not e.issue for e in packs)
            assert all(e.panel_simd == (stage.endswith("Tokens") or (stage == "PackDy" and e.x == 0)) for e in packs)
            assert sorted((e.x, e.y) for e in packs) == [(b, s) for b in range(2) for s in range(8)]
        # Four W1 tiles use SIMD. Two W2 tiles retain warp striping across three cores.
        for stage, simd in (("PackW1", 1), ("PackW2", 0), ("PackW1Transposed", 0)):
            packs = [e for e in events if e.slot == slot and e.stage == stage]
            assert sorted(e.core for e in packs) == list(range(b.cores))
            assert all(not e.issue and e.x == simd for e in packs)
        tiles = [(e.x, e.y) for e in events if e.slot == slot and e.stage == "DownDgrad"]
        assert sorted(tiles) == [(0, 0), (1, 0)]
        assert sum(e.stage == "Recompute" and e.slot == slot for e in events) == 4


@pytest.mark.parametrize("n", [3, 257, 513, 8193])
def test_l1_tile_ring(n):
    # Wgrad walks the complete K chain, including a 33rd partial panel at 8193 rows.
    args, cfg = parse_args(
        ["--hidden", "768", "--ffn", "512", "--expert-per-rank", "1", "--topk", "1", "--seq", str(n)], 1
    )
    storage = torch.zeros(cfg.size, dtype=torch.uint8, device="npu")
    case = prepare_random(cfg, 0, storage, (storage.data_ptr(),), args)
    first = case.outputs(False)
    case.meta.buffer.cores = 1
    case.launch(first, False, lambda: None)
    case.check(first, False)

    # Reassign the same output tiles to three workers and check deterministic reduction.
    again = case.outputs(False)
    case.meta.buffer.cores = 3
    case.launch(again, False, lambda: None)
    for name in first:
        assert torch.equal(first[name].view(torch.uint8), again[name].view(torch.uint8)), name
