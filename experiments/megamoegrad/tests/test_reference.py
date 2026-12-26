"""CPU-only checks of the numerical oracle, forward fixtures and runner."""

from types import SimpleNamespace

import pytest
import torch

from experiments.megamoegrad import Layout
from . import check_ep32 as full
from . import reference as cpu
from .device_cases import error_metrics, expect_pipeline
from .run_megamoegrad import load_routes, parse_args, timing_summary


@pytest.mark.parametrize("width", [1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 513])
def test_mx_groups_and_padding(width):
    x = torch.zeros(3, width)
    x[1, ::32] = 448
    x[2, ::32] = -0.125
    if width > 32:
        x[1, 32] = 2.0**-15  # would vanish with a scale shared across groups
    torch.testing.assert_close(cpu.mx(x), x, rtol=0, atol=0)
    torch.testing.assert_close(
        cpu.mx(torch.tensor([[1.0625, 1.1875, 448.0]])), torch.tensor([[1.0, 1.25, 448.0]]), rtol=0, atol=0
    )


@pytest.mark.parametrize("limit", [1.0, float("inf")])
def test_swiglu_derivative_against_autograd(limit):
    gate = torch.tensor([[1.0, -2.0, 1.0, -1.0], [2.0, 0.5, 3.0, -0.5], [-1.0, 2.0, 1.0, 0.5]])
    p = torch.tensor([[0.0], [0.5], [1.0]])
    w1, w2 = torch.eye(4), torch.eye(4)[:2]
    x, dy = torch.ones(3, 4), torch.ones(3, 4)
    dx, dp, dw1, dw2 = cpu.ref(x, dy, w1, w2, p, gate.bfloat16(), limit=limit)
    saved, prob = gate.requires_grad_(), p.requires_grad_()
    g, v = saved.chunk(2, -1)
    u = torch.nn.functional.silu(g.clamp(max=limit)) * v.clamp(-limit, limit) * prob
    dz, expected_dp = torch.autograd.grad(((u @ w2) * dy).sum(), (saved, prob))
    torch.testing.assert_close(dp, expected_dp[:, 0])
    torch.testing.assert_close(dx, cpu.mx(dz))
    torch.testing.assert_close(dw1, x.T @ cpu.mx(dz.T).T)
    torch.testing.assert_close(dw2, cpu.mx(u.T) @ dy)
    assert dp[0] != 0 and dx[0].count_nonzero() == 0


@pytest.mark.parametrize("mode", cpu.MODES)
@pytest.mark.parametrize("replicas", [False, True])
def test_routes_have_one_inverse_and_valid_owners(mode, replicas):
    cfg = Layout(256, 256, 3, 17, 2)
    world = 4
    ids = cpu.routes(cfg, world, mode, 91)
    assert torch.equal(ids, cpu.routes(cfg, world, mode, 91))
    plan, tables = cpu.placement(ids, cfg.local, replicas, hot=mode == "imbalanced")
    seen = torch.zeros_like(ids)
    for rank, rows in enumerate(tables):
        slot, src, t, lane = rows.long().T
        assert (slot[1:] >= slot[:-1]).all()
        assert ((slot >= 0) & (slot < 2 * cfg.local)).all()
        owners = torch.cat((rank * cfg.local + torch.arange(cfg.local), plan[rank]))
        assert (owners[slot] >= 0).all()
        assert (owners[slot] == ids[src, t, lane]).all()
        assert ((plan[rank] // cfg.local) != rank).all()
        assert (plan[rank] >= 0).sum() == slot[slot >= cfg.local].unique().numel()
        seen.index_put_((src, t, lane), torch.ones_like(src, dtype=seen.dtype), accumulate=True)
    assert torch.equal(seen, (ids >= 0).int())
    if not replicas:
        assert (plan == -1).all()
    if mode == "imbalanced":
        assert (ids[:, -1, -1] == -1).all()
        if replicas:
            assert (plan == 0).sum() == world - 1
    if not replicas and mode.startswith("rank-balanced"):
        assert all(len(rows) == cfg.capacity * cfg.topk for rows in tables)
    if mode == "rank-balanced-empty":
        assert (ids % cfg.local == 0).all()


@pytest.mark.parametrize("values", [[0, 0], [0, 2], [-2, 0]])
def test_invalid_route_ids(values):
    with pytest.raises(ValueError):
        cpu.placement(torch.tensor([[values]], dtype=torch.int32), 2, False)


@pytest.mark.parametrize("duplicate", [True, False])
def test_missing_or_duplicate_inverse(duplicate):
    cfg = Layout(256, 256, 1, 2, 1)
    batch = cpu.make_batch(cfg, 1, "balanced", 19)
    rows = batch.rows[0]
    batch.rows[0] = torch.cat((rows, rows[:1])) if duplicate else rows[:1]
    with pytest.raises(ValueError, match="inverse route"):
        cpu.reference(batch, cfg, 0, shared=False, limit=1)


def test_fold_all_replicas_into_one_owner(monkeypatch):
    # Four physical slots hold the same logical expert. Each contributes
    # exactly three rows. Each source must see only its own three dX and dP.
    cfg = Layout(256, 256, 1, 3, 1)
    batch = cpu.make_batch(cfg, 4, "imbalanced", 0)
    batch.x.fill_(1)
    batch.dy.fill_(1)
    batch.prob.fill_(0.5)
    w1, w2 = torch.cat((torch.eye(256), torch.eye(256)), 1), torch.eye(256)
    monkeypatch.setattr(cpu, "weight_pair", lambda *_: ((w1,), (w2,)))
    for rank in (0, 1):
        grads = cpu.reference(batch, cfg, rank, shared=False, limit=1)
        rows = 12 if rank == 0 else 0
        assert (grads["dw1"][..., :256] == rows * 15 / 32).all()
        assert (grads["dw1"][..., 256:] == rows * 3 / 8).all()
        assert (grads["dw2"] == rows * 3 / 8).all()
        assert (grads["dx"] == 27 / 32).all()
        torch.testing.assert_close(grads["dp"], torch.full_like(grads["dp"], 256 * torch.sigmoid(torch.tensor(1.0))))


@pytest.mark.parametrize("tails", [False, True])
@pytest.mark.parametrize("rank", [0, 31])
def test_ep32_inverse_and_slot_counts(tails, rank):
    rows, ids, plan = full.forward_fixture(rank, tails)
    slot, src, t, lane = rows.long().T
    counts = torch.full((2 * full.L,), 2048)
    if tails:
        counts[0], counts[1] = 2040, 2056
    assert torch.equal(slot.bincount(), counts)
    assert (slot[1:] >= slot[:-1]).all()
    assert ((src + t + lane) % full.P == rank).all()
    assert (t * full.K + lane).unique().numel() == full.T * full.K
    dst = (rank + t + lane) % full.P
    owner = torch.where(slot < full.L, dst * full.L + slot, plan[dst, slot % full.L])
    assert (ids[t, lane] == owner).all()
    assert torch.equal(plan.flatten().sort().values, torch.arange(full.P * full.L))


@pytest.mark.parametrize("tails", [False, True])
@pytest.mark.parametrize(
    "world,local,n,k",
    [
        (2, 8, 4096, 8),
        (3, 5, 53, 7),
        (4, 8, 128, 8),
        (8, 3, 32, 5),
        (16, 8, 17, 1),
        (64, 2, 8, 3),
        (2, 4, 2, 8),
        (4, 8, 5, 7),
    ],
)
def test_ep_replica_coverage(world, local, n, k, tails):
    cfg = Layout(512, 256, local, n, k, replica_returns=local)
    fixtures = [full.forward_fixture(rank, tails, world, cfg) for rank in range(world)]
    ids = torch.stack([item[1] for item in fixtures])
    sorted_ids = ids.sort(dim=-1).values
    assert (sorted_ids[:, :, 1:] != sorted_ids[:, :, :-1]).all()
    plan = fixtures[0][2]
    assert plan.shape == (world, local)
    assert (plan // local != torch.arange(world)[:, None]).all()
    assert torch.equal(plan.flatten().sort().values, torch.arange(world * local))
    if world == 2:
        assert torch.equal(plan, torch.arange(2 * local).view(2, local).flip(0))
    prob = full.probabilities(cfg)
    assert (prob.sum(1) == 1).all()
    seen = torch.zeros_like(ids)
    expected = torch.bincount(
        ids.flatten().long(), weights=prob.expand(world, n, k).reshape(-1), minlength=world * local
    ).view(world, local)
    for rank, (rows, _, peers) in enumerate(fixtures):
        assert torch.equal(peers, plan)
        slot, src, t, lane = rows.long().T
        assert len(rows) == n * k and (slot[1:] >= slot[:-1]).all()
        counts = torch.bincount(slot, minlength=2 * local)
        assert (counts > 0).all()
        if not tails and n % (2 * local) == 0:
            assert (counts == n * k // (2 * local)).all()
        logical = torch.where(slot < local, rank * local + slot, plan[rank, slot % local])
        assert (ids[src, t, lane] == logical).all()
        seen.index_put_((src, t, lane), torch.ones_like(src, dtype=seen.dtype), accumulate=True)
        mass = torch.bincount(slot, weights=prob[t, lane]).view(2, local).sum(0)
        torch.testing.assert_close(mass, expected[rank], rtol=0, atol=0)
    assert (seen == 1).all()


@pytest.mark.parametrize("world", [2, 8, 32, 36, 64])
@pytest.mark.parametrize("tails", [False, True])
def test_default_pipeline_is_independent_of_ep(world, tails):
    rows, ids, plan = full.forward_fixture(world - 1, tails, world)
    assert expect_pipeline(full.LAYOUT, [rows])
    assert plan.numel() == world * full.L
    assert ids.shape == (full.T, full.K)


def test_block_mask_capacity_is_collective():
    rows = torch.zeros(8193, 4, dtype=torch.int32)
    assert expect_pipeline(full.LAYOUT, [rows[:8192], rows[:257]])
    assert not expect_pipeline(full.LAYOUT, [rows[:257], rows])
    assert not expect_pipeline(full.LAYOUT, [rows[:257], rows[:0]])


def test_ep_runner_uses_torchrun_world_and_dimensions():
    for world in (2, 4, 8, 16, 32, 64):
        for argv in (["--case", "ep"], ["--ep", str(world)], ["--case", f"ep{world}"]):
            args, cfg = parse_args(argv, world)
            assert args.ep == world and args.flexbal and args.shared_expert == "fused"
            assert cfg == full.LAYOUT
    _, cfg = parse_args(
        ["--ep", "3", "--expert-per-rank", "5", "--seq", "53", "--topk", "7", "--hidden", "512", "--ffn", "256"], 3
    )
    assert cfg == Layout(512, 256, 5, 53, 7, replica_returns=5)
    for argv, world in (
        (["--ep", "4"], 2),
        (["--case", "ep"], 1),
        (["--ep", "2", "--seq", "1"], 2),
        (["--ep", "2", "--topk", "17"], 2),
    ):
        with pytest.raises(SystemExit):
            parse_args(argv, world)


@pytest.mark.parametrize("suffix", ["npy", "npz"])
def test_replay_routes(tmp_path, suffix):
    np = pytest.importorskip("numpy")
    path = tmp_path / ("ids." + suffix)
    cfg = Layout(256, 256, 1, 5, 2)
    ids = cpu.routes(cfg, 2, "balanced", 0)
    if suffix == "npy":
        np.save(path, ids.numpy())
    else:
        np.savez(path, skew=torch.stack((ids.flip(-1), ids)).numpy())
    args = SimpleNamespace(routes=path, route_key="skew", microbatch=int(suffix == "npz"))
    assert torch.equal(load_routes(args, cfg, 2), ids)
    args.microbatch += 1
    with pytest.raises(ValueError, match="int32"):
        load_routes(args, cfg, 2)


def test_runner_shapes_and_unsupported_combinations():
    args, cfg = parse_args(["--case", "ep32"], 32)
    assert cfg == full.LAYOUT and args.save_shared_gate_up and args.flexbal
    _, cfg = parse_args(["--flexbal", "--routing-mode", "imbalanced"], 8)
    assert cfg.replica_returns == 7
    for options in (
        ["--case", "ep32"],
        ["--skip-precision"],
        ["--swiglu-limit", "nan"],
        ["--save-shared-gate-up"],
        ["--topk", "17"],
    ):
        with pytest.raises(SystemExit):
            parse_args(options, 8)


def test_compare_per_expert_and_aggregate_per_round():
    gold = torch.tensor([[[1000.0]], [[1.0]]])
    bad = gold.clone()
    bad[1] = 0
    with pytest.raises(AssertionError, match=r"dw1\[1\]"):
        error_metrics("dw1", bad, gold)
    with pytest.raises(AssertionError, match="NaN"):
        error_metrics("dp", torch.tensor([float("nan")]), torch.ones(1))
    summary = timing_summary([[5, 2, 4], [3, 6, 1]])
    assert summary == dict(round_max_us=[5, 6, 4], mean_us=5, p50_us=5, p95_us=6)
    for samples in ([], [[1], [1, 2]], [[float("inf")]], [[0]]):
        with pytest.raises(ValueError):
            timing_summary(samples)
