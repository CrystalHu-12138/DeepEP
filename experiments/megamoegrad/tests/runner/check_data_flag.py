"""Audit separate EP2–EP8 Data-as-Flag Timer captures against the precision routing snapshot."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from experiments.megamoegrad import timer
from experiments.megamoegrad.tests.runner.check_usr001 import check_buffers, check_depth


def audit(rank, ranks, directory, output, step, direct=False, credits=4):
    rows = ranks[rank]["slot_rows"]
    replicas = {j + 8: g // 8 for j, g in enumerate(ranks[rank]["replica_experts"]) if rows[j + 8]}
    outgoing = [(g % 8, p * 8 + j) for p, r in enumerate(ranks)
                for j, g in enumerate(r["replica_experts"]) if r["slot_rows"][8 + j] and g // 8 == rank]
    raw = np.load(directory / f"rank{rank}.npy", mmap_mode="r")
    workers = raw.shape[1] // 3
    assert workers in (28, 32)
    shards = 294 if workers == 28 else 224
    assert len(raw) == 30
    previous = None
    early = []
    swept = []
    dx_pairs = []
    leads, packs = [], []
    overlaps = []
    expect_cache = None
    dispatch_widths = []
    for iteration, sample in enumerate(raw, 1):
        ev = timer.decode(sample)
        assert ev[0].rank == rank
        plans = [e for e in ev if e.stage == "DispatchPlan"]
        if plans:
            assert sorted(e.core for e in plans) == list(range(workers))
            mask = sum(1 << ((slot + 8) % 16) for slot, n in enumerate(rows) if n)
            width, = {e.x for e in plans}
            assert all(e.y == mask for e in plans)
            dispatch_widths.append(width)
            last_group = [-1] * workers
            for e in ev:
                if e.stage == "GetPair":
                    group = ((e.slot + 8) % 16) // width
                    assert group >= last_group[e.core]
                    last_group[e.core] = group
        cache = [e for e in ev if e.stage == "PairCache"]
        if expect_cache is None:
            expect_cache = bool(cache)
        assert bool(cache) == expect_cache
        if cache:
            assert direct and len(ranks) == 2
            assert sorted(e.core for e in cache) == list(range(workers))
            bound, = [e.y for e in ev if e.stage == "SealLimit" and e.x == (rank ^ 1)]
            assert all(e.y == bound for e in cache)
            reads = [e for e in ev if e.stage == "PairGet"]
            if reads:
                readers = workers - 8
                expected = [(c, bound*(c+1)//readers - bound*c//readers) for c in range(readers)]
                assert sorted((e.core,e.y) for e in reads) == [(c,n) for c,n in expected if n]
                assert sum(e.y for e in reads) == bound
                quiet = {e.core:e.start_cycle for e in cache}
                assert all(e.end_cycle <= quiet[e.core] for e in reads)
            ready = max(e.end_cycle for e in cache)
            assert all(e.start_cycle >= ready for e in ev if e.stage == "GetPair")
        reset = [e for e in ev if e.stage == "FlagReset"]
        assert len(reset) == workers and len({(e.x, e.y) for e in reset}) == 1
        assert reset[0].x == reset[0].y % 2 and (previous is None or reset[0].y == previous + 1)
        previous = reset[0].y
        check_depth(ev, credits)
        overlaps.append(sum(e.stage=="DwOverlap" for e in ev))
        assert len({e.paired_k for e in ev if e.stage in timer.GEMMS}) <= 1
        if all(n == 2048 for n in rows):
            assert len({e.unrolled_ring for e in ev if e.stage in timer.GEMMS and e.slot >= 0}) == 1
        assert len({e.fix_only for e in ev if e.stage in timer.GEMMS and e.slot >= 0}) <= 1
        dx_pairs.append(check_buffers(ev, pull=True)["dx_pairs"])
        if direct:
            assert not any(e.stage in ("WeightStage", "DwStage") for e in ev)
        else:
            assert not any(e.stage == "WeightScalePost" for e in ev)
        assert all(e.transport_stage == "UrmaDx" for e in ev if e.stage == "PutDx")
        if any(e.stage == "DxCastStage" for e in ev):
            for i,e in enumerate(ev):
                if e.stage == "PutDx" and e.dx_bank < 0:
                    cast,post = ev[i-2:i]
                    assert (cast.stage,post.stage) == ("DxCastStage","DxPostStage")
                    assert all((x.slot,x.core,x.x) == (e.slot,e.core,e.x) for x in (cast,post))
                    assert post.y == e.peer_mask and cast.y == e.y
        if len(ranks) in (2, 8) and all(r["slot_rows"] == [2048]*16 for r in ranks):
            remote_rows = 4096 * 8 * (len(ranks) - 1) // len(ranks)
            assert sum(e.remote_rows for e in ev if e.stage == "PutDx") == remote_rows
        leads.append(sum(e.lead_c3 for e in ev))
        teams = [e for e in ev if e.stage == "MatrixTeam"]
        if teams:
            assert len(teams) == workers and len({e.x for e in teams}) == 1
            assert len({e.y >> 1 for e in teams}) == 1
            assert {e.core for e in teams} == set(range(workers))
        # Check actual logical work independent of physical tile assignment.
        for op, width in (("DownDgrad",7), ("GateUpDgrad",14)):
            issued = Counter((e.slot,e.x,e.y) for e in ev if e.stage == op and e.slot >= 0)
            assert issued == Counter((s,b,j) for s,n in enumerate(rows)
                                     for b in range((n+255)//256) for j in range(width))
        counts = Counter(e.core for e in ev if e.stage == "PackDy" and e.slot >= 0)
        packs.append([counts[i] for i in range(workers)])
        inputs = Counter((e.slot, e.x, e.y) for e in ev if e.stage == "PackDy" and e.slot >= 0)
        assert inputs == Counter((s, b, i) for s,n in enumerate(rows)
                                 for b in range((n + 255) // 256) for i in range(8))
        if any(e.stage == "DgradDone" for e in ev):
            ops = ("DownDgrad", "GateUpDgrad", "Recompute")
            issued = {}
            for e in ev:
                if e.stage in ops:
                    key = (e.core,e.slot,e.x,e.y,ops.index(e.stage))
                    assert key not in issued
                    issued[key] = e.end_cycle
                elif e.stage == "DgradDone":
                    key = (e.core,e.slot,e.x,e.y & 65535,e.y >> 16)
                    assert issued.pop(key) <= e.start_cycle
            assert not issued
        timer.check_dw_returns(ev, 3584, 1792, replicas)
        timer.validate_dx_returns(ev, rows=rows, workers=workers, hidden=3584, stride=True)
        assert sum(e.y for e in ev if e.stage == "DxPrefix") == 1
        plans = [e.y for e in ev if e.stage == "PullPlan"]
        vectors = plans[0]
        assert len(plans) == 3 * workers and set(plans) == {vectors}
        assert vectors in (workers, workers - min(8, len(outgoing)))
        # Weight senders may join the full-width vector team after release.
        first = 0 if any(e.stage == "WeightPost" and e.core == 0 for e in ev) else workers - min(8, len(outgoing))
        expected = Counter((h, t, part, first + i % (workers - first)) for i, (h, t) in enumerate(outgoing) for part in range(2))
        for stage in ("WeightScalePost" if direct else "WeightStage", "WeightPost", "WeightConfirm"):
            assert Counter((e.slot, e.x, e.y, e.core) for e in ev if e.stage == stage) == expected
        pending = {}
        matrices = {}
        completed = set()
        row_tags = set()
        for e in ev:
            if e.stage in ("WeightStage", "WeightPost", "WeightScalePost", "WeightConfirm"):
                key = e.slot, e.x, e.y, e.core
                if direct:
                    order = ("WeightPost", "WeightScalePost", "WeightConfirm")
                else:
                    order = ("WeightStage", "WeightPost", "WeightConfirm")
                index = pending.get(key, 0)
                assert e.stage == order[index], (key, e)
                pending[key] = index + 1
            if (e.slot >= 0 or e.wide_wgrad) and e.stage in ("DownWgrad", "GateUpWgrad"):
                key = (e.slot, e.x, e.y, e.stage == "GateUpWgrad")
                assert key not in matrices
                matrices[key] = (e.core, e.end_cycle, e.wide_wgrad)
                if e.row_wgrad:
                    row_tags.add(key)
            if e.stage == "LocalDwDone":
                key = (e.slot, e.x, e.y & 65535, bool(e.y >> 16))
                core, end, wide = matrices[key]
                assert key not in completed and core == e.core and end <= e.start_cycle and wide == e.wide_wgrad
                assert e.row_wgrad == (key in row_tags)
                completed.add(key)
        assert completed == matrices.keys()
        logical = Counter((s,m+i,n,up) for (s,m,n,up),(_,_,wide) in matrices.items() for i in range(1+wide))
        shared = {e.wide_wgrad for e in ev if e.slot == -1 and e.stage in
                  ("PackXTokens", "PackUTokens", "DownWgrad", "GateUpWgrad", "LocalDwDone")}
        assert len(shared) <= 1
        targets = [s for s, count in enumerate(rows) if count] + ([-1] if True in shared else [])
        assert logical == Counter((s,m,n,up) for s in targets
                                  for up in (False,True) for m in range(28 if up else 14) for n in range(14))
        widths = {e.wide_wgrad for e in ev if e.slot >= 0 and e.stage in
                  ("PackXTokens","PackUTokens","DownWgrad","GateUpWgrad","LocalDwDone")}
        assert len(widths) <= 1
        release = {(e.lane, e.core): e for e in ev if e.stage == "QpRelease"}
        assert {c for lane, c in release if lane == "AIV0"} == set(range(first, min(workers, first + len(outgoing))))
        assert {c for lane, c in release if lane == "AIV1"} == set(range(workers))
        for e in ev:
            if e.stage == "WeightConfirm":
                assert e.end_cycle <= release["AIV0", e.core].start_cycle
            elif e.stage in ("DwStage", "PutDw1", "PutDw2", "PutDx", "DxCastStage", "DxPostStage", "DxSubmit", "UrmaDwQuiet"):
                assert e.end_cycle <= release["AIV1", e.core].start_cycle
                if ("AIV0", e.core) in release:
                    assert e.start_cycle >= release["AIV0", e.core].end_cycle
        assert Counter((e.slot, e.x) for e in ev if e.stage == "WeightProbe" and e.y) == Counter(
            {(s, p): vectors for s in replicas for p in range(2)})
        if not direct:
            assert Counter((e.slot, e.x) for e in ev if e.stage == "DwStage") == Counter(
                (s, k) for s in replicas for k in range(shards))
        assert sum(e.stage == "DwConfirm" for e in ev) == shards * len(replicas)
        reduced = [e for e in ev if e.stage == "DwShardReduce"]
        assert Counter((e.slot, e.x, e.y) for e in reduced) == Counter(
            (h, i, k) for i, (h, _) in enumerate(outgoing) for k in range(shards))
        seen = {}
        for e in reduced:
            key = e.slot, e.y
            assert e.x > seen.get(key, -1)
            seen[key] = e.x
        joined = {e.core: e.start_cycle for e in ev if e.stage == "SyncReturns" and e.lane == "AIV0"}
        early.append(sum(e.end_cycle <= joined[e.core] for e in reduced))
        markers = [e for e in ev if e.stage == "DwSweep"]
        starts = {e.core: e.end_cycle for e in markers}
        if markers:
            assert len(markers) == len(starts) == workers
            assert all(e.x == len(outgoing) * e.y and e.end_cycle <= joined[e.core] for e in markers)
        swept.append(sum(starts[e.core] <= e.start_cycle and e.end_cycle <= joined[e.core]
                         for e in reduced if e.core in starts))
        if iteration == step:
            timer.export_trace(sample, output, iteration)
    assert not dispatch_widths or (len(dispatch_widths) == len(raw) and len(set(dispatch_widths)) == 1)
    return dict(rank=rank, samples=len(raw), dispatch_width=dispatch_widths[0] if dispatch_widths else None,
                sent=len(replicas)*shards, reduced=len(outgoing)*shards,
                early=early, swept=swept, dx_pairs=dx_pairs, c3_ahead=leads, pack_tasks=packs, dw_overlap=overlaps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("precision", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step", type=int, default=19, choices=range(1, 31))
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--credits", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    ranks = json.loads(args.precision.read_text())["ranks"]
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(audit, r, ranks, args.directory, args.output, args.step, args.direct, args.credits)
                for r in range(len(ranks))]
        print(json.dumps([job.result() for job in jobs]))
