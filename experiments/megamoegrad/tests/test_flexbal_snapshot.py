"""CPU regression tests for the handoff between two independently built wheels."""
from unittest.mock import Mock

import pytest
import torch

from experiments.megamoegrad import Layout
from .export_flexbal import pack
from .flexbal_snapshot import load_snapshot, physical_rows
from .reference import batch_weights, reference, saved_gate
from .run_megamoegrad import parse_args


def test_ep_selects_device_plan_by_default():
    args, _ = parse_args(["--ep", "8"], 8)
    assert args.flexbal_input.name == "flexbal-ep8" and args.shared_weight == "mx"
    legacy, _ = parse_args(["--ep", "8", "--analytical"], 8)
    assert legacy.analytical and not legacy.flexbal_input
    with pytest.raises(SystemExit):
        parse_args(["--analytical", "--flexbal-input", "snap"], 8)


def test_multiple_contributors_and_empty_destinations():
    mapping = torch.tensor([[0, -1], [1, 0], [2, 0]], dtype=torch.int32)
    ids = torch.zeros((3, 2, 1), dtype=torch.int32)
    physical = torch.tensor([0, 3, 5, 3, 0, 5], dtype=torch.int32).view_as(ids)
    copies, rows, returns = physical_rows(ids, physical, mapping)
    assert copies.tolist() == [[-1], [0], [0]] and returns == 2
    assert rows[1].tolist() == [[1, 0, 1, 0], [1, 1, 1, 0]]
    assert rows[2].tolist() == [[1, 1, 0, 0], [1, 2, 1, 0]]
    physical.zero_()
    mapping[:, 1] = -1
    _, rows, returns = physical_rows(ids, physical, mapping)
    assert returns == 0 and list(map(len, rows)) == [6, 0, 0]
    physical[0, 0] = 3
    with pytest.raises(ValueError, match="physical IDs"):
        physical_rows(ids, physical, mapping)


def test_profile_worker_uses_snapshot_without_precision(monkeypatch, tmp_path):
    from . import run_megamoegrad as runner

    args, cfg = parse_args(["--flexbal-input", str(tmp_path), "--perf"], 2)
    group = Mock()
    group.rank.return_value, group.size.return_value = 0, 2
    group.all_gather.side_effect = lambda value, _: [value, value]
    monkeypatch.setattr(runner, "mapped_window", lambda *a: (torch.zeros(512), (512, 1024)))
    prepare = Mock()
    monkeypatch.setattr(runner, "prepare_random", prepare)
    batch = object()
    case = runner.run(args, cfg, "cpu", group, object(), batch)
    assert prepare.call_args.kwargs["batch"] is batch and args.skip_precision
    case.enqueue_batch.assert_called_once_with()
    case.validate.assert_not_called()
    group.barrier.assert_not_called()


def test_quantized_planes():
    data = torch.arange(64 * 128).reshape(1, 64, 128).byte()
    sf = torch.arange(64 * 4).reshape(1, 64, 2, 2).byte()
    q, scale = pack((data, sf))
    assert q.shape == (1, 128, 64) and scale.shape == (1, 4, 64)
    assert q.is_contiguous() and scale.is_contiguous()
    for col in range(4):
        assert torch.equal(scale[0, col], sf[0, :, col // 2, col % 2])
    assert torch.equal(q[0], data[0].T)


def test_snapshot_replays_owner_weights_and_gradients(tmp_path):
    cfg = Layout(256, 256, 1, 2, 1)
    mapping = torch.tensor([[0, -1], [1, 0]], dtype=torch.int32)
    for r in range(2):
        def pair(n):
            data = torch.full((1, n, 256), r+1., dtype=torch.float32).to(torch.float8_e4m3fn)
            return pack((data, torch.full((1, n, 4, 2), 117, dtype=torch.uint8)))
        weights = [pair(512), pair(256)]
        part = dict(session="same", rank=r, world=2, seed=9, routing="random", profile="random",
                    proportional=False, capacity=4, physical=torch.tensor([[3], [2]], dtype=torch.int32),
                    mapping=mapping, weights=weights, shared=weights,
                    x=torch.ones(2, 256, dtype=torch.bfloat16), dy=torch.ones(2, 256, dtype=torch.bfloat16),
                    ids=torch.tensor([[0], [1]], dtype=torch.int32), p=torch.ones(2, 1))
        torch.save(part, tmp_path / f"rank{r}.pt")
    batch, returns, info = load_snapshot(tmp_path, cfg, 2)
    assert returns == 1 and info["seed"] == 9
    assert batch_weights(batch, cfg, 1, 0)[0][0][0, 0] == 2**-9
    # Rank 1 executes its own expert followed by a copy of rank 0.
    assert saved_gate(batch, cfg, 1)[:, 0].tolist() == [.5, .5, .25, .25]
    result = reference(batch, cfg, 0, shared=True, limit=float("inf"))
    assert result["dw1"].abs().sum() > 0 and result["shared_dw2"].abs().sum() > 0
    part["session"] = "another"
    torch.save(part, tmp_path / "rank1.pt")
    with pytest.raises(ValueError, match="mixed"):
        load_snapshot(tmp_path, cfg, 2)
