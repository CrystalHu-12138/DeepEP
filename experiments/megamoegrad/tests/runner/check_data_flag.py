"""Audit separate EP2–EP8 Data-as-Flag Timer captures against the precision routing snapshot."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from experiments.megamoegrad import timer
from experiments.megamoegrad.tests.runner.check_usr001 import check_depth


def audit(rank, ranks, directory, output, step):
    rows = ranks[rank]["slot_rows"]
    replicas = {j + 8: g // 8 for j, g in enumerate(ranks[rank]["replica_experts"]) if rows[j + 8]}
    outgoing = [(g % 8, p * 8 + j) for p, r in enumerate(ranks)
                for j, g in enumerate(r["replica_experts"]) if r["slot_rows"][8 + j] and g // 8 == rank]
    raw = np.load(directory / f"rank{rank}.npy", mmap_mode="r")
    assert len(raw) == 30
    previous = None
    early = []
    for iteration, sample in enumerate(raw, 1):
        ev = timer.decode(sample)
        assert ev[0].rank == rank
        reset = [e for e in ev if e.stage == "FlagReset"]
        assert len(reset) == 32 and len({(e.x, e.y) for e in reset}) == 1
        assert reset[0].x == reset[0].y % 2 and (previous is None or reset[0].y == previous + 1)
        previous = reset[0].y
        check_depth(ev)
        timer.check_dw_returns(ev, 3584, 1792, replicas)
        timer.validate_dx_returns(ev, rows=rows, workers=32, hidden=3584, stride=True)
        assert sum(e.y for e in ev if e.stage == "DxPrefix") == 1
        plans = [e.y for e in ev if e.stage == "PullPlan"]
        vectors = plans[0]
        assert len(plans) == 96 and set(plans) == {vectors}
        assert vectors in (32, 32 - min(8, len(outgoing)))
        first = vectors % 32
        expected = Counter((h, t, part, first + i % (32 - first)) for i, (h, t) in enumerate(outgoing) for part in range(2))
        for stage in ("WeightStage", "WeightPost", "WeightConfirm"):
            assert Counter((e.slot, e.x, e.y, e.core) for e in ev if e.stage == stage) == expected
        release = {(e.lane, e.core): e for e in ev if e.stage == "QpRelease"}
        assert {c for lane, c in release if lane == "AIV0"} == set(range(first, min(32, first + len(outgoing))))
        assert {c for lane, c in release if lane == "AIV1"} == set(range(32))
        for e in ev:
            if e.stage == "WeightConfirm":
                assert e.end_cycle <= release["AIV0", e.core].start_cycle
            elif e.stage in ("DwStage", "PutDx", "DxSubmit", "UrmaDwQuiet"):
                assert e.end_cycle <= release["AIV1", e.core].start_cycle
                if ("AIV0", e.core) in release:
                    assert e.start_cycle >= release["AIV0", e.core].end_cycle
        assert Counter((e.slot, e.x) for e in ev if e.stage == "WeightProbe" and e.y) == Counter(
            {(s, p): vectors for s in replicas for p in range(2)})
        assert Counter((e.slot, e.x) for e in ev if e.stage == "DwStage") == Counter(
            (s, k) for s in replicas for k in range(224))
        assert sum(e.stage == "DwConfirm" for e in ev) == 224 * len(replicas)
        reduced = [e for e in ev if e.stage == "DwShardReduce"]
        assert Counter((e.slot, e.x, e.y) for e in reduced) == Counter(
            (h, i, k) for i, (h, _) in enumerate(outgoing) for k in range(224))
        seen = {}
        for e in reduced:
            key = e.slot, e.y
            assert e.x > seen.get(key, -1)
            seen[key] = e.x
        joined = {e.core: e.start_cycle for e in ev if e.stage == "SyncReturns" and e.lane == "AIV0"}
        early.append(sum(e.end_cycle <= joined[e.core] for e in reduced))
        if iteration == step:
            timer.export_trace(sample, output, iteration)
    return dict(rank=rank, samples=len(raw), sent=len(replicas)*224, reduced=len(outgoing)*224, early=early)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("precision", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step", type=int, default=19, choices=range(1, 31))
    args = parser.parse_args()
    ranks = json.loads(args.precision.read_text())["ranks"]
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(audit, r, ranks, args.directory, args.output, args.step) for r in range(len(ranks))]
        print(json.dumps([job.result() for job in jobs]))
