"""From a completed EP8 run root: python3 check_ownerpack.py > ownerpack.json."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path("src/experiments/megamoegrad").resolve()))
import timer


def check(rank, stride=False):
    report = json.loads(Path("precision/precision.json").read_text())
    cfg = report["config"]
    if (cfg["ep"],cfg["expert_per_rank"],cfg["hidden"],cfg["ffn"],cfg["seq"],cfg["topk"]) != (8,8,3584,1792,4096,8):
        raise ValueError("expected EP8 balanced case")
    outgoing = {}
    for peer, row in enumerate(report["ranks"]):
        if row["slot_rows"] != [2048]*16 or len(row["replica_experts"]) != 8:
            raise ValueError("unexpected slot layout")
        for j, expert in enumerate(row["replica_experts"]):
            owner, home = divmod(expert,8)
            if owner != rank:
                continue
            if home in outgoing or rank == peer:
                raise ValueError("invalid or repeated active owner")
            outgoing[home] = peer,j
    if len(outgoing)!=8:
        raise ValueError("missing home")
    replicas = {8+j:g//8 for j,g in enumerate(report["ranks"][rank]["replica_experts"])}
    stamps = np.load(f"timer/rank{rank}.npy", mmap_mode="r", allow_pickle=False)
    if len(stamps)!=30:
        raise ValueError("expected 30 snapshots")
    results = []
    for step,raw in enumerate(stamps,1):
        try:
            ev = timer.decode(raw)
            if ev[0].rank!=rank or raw.shape[0]!=96:
                raise ValueError("rank/grid")
            t = timer.check_ownerpack(ev,local=8,workers=32,hidden=3584,intermediate=1792,
                                      outgoing=outgoing,incoming=range(8))
            if (t["tiles"], t["bytes_sent"], t["drains"], t["publications"], t["accepted"]) != (
                    4704,158957568,512,16,512):
                raise ValueError(f"bad owner totals {t}")
            timer.check_dw_returns(ev,3584,1792,replicas,expected_groups=4)
            timer.validate_dx_returns(ev,rows=[2048]*16,workers=32,hidden=3584,stride=stride)
            dx = timer.dx_stride_stats(ev,3584)
            stats = timer.row_return_stats(ev,3584)
            if (sum(x["rows"] for x in dx.values()) != 32768 or
                    sum(x["pairs"] for x in dx.values()) != (16384 if stride else 0) or
                    (stats["dx"],stats["dp"],stats["dx_bytes"],stats["dp_bytes"]) !=
                    (4096,4096,32768*7168,32768*4)):
                raise ValueError(f"invalid dX/dP plan {dx} {stats}")
            t.update(dx=dx, row_returns=stats)
            for stage in ("PackW2","PackW1"):
                if {e.core for e in ev if e.stage==stage and e.slot==-1} != set(range(32)):
                    raise ValueError("missing shared weights")
            start = min(e.start_cycle for e in ev)
            def us(cycle):
                return (cycle-start)/timer.CYCLES_PER_US
            service = [0]*32
            for e in ev:
                if e.lane=="AIV0" and (e.stage.startswith("Owner") or e.stage in (
                        "GetPair","PackDy","PackDyTokens","PackXTokens","PutDx","PutDp",*timer.DW_PUTS)):
                    service[e.core] += e.duration_us
            t.update(step=step,first_replica_c3_us=us(min(e.end_cycle for e in ev
                     if e.stage=="DownDgrad" and e.slot>=8)),
                     last_publish_us=us(max(e.end_cycle for e in ev if e.stage.startswith("OwnerPublish"))),
                     latest_aiv0_us=us(max(e.start_cycle for e in ev if e.lane=="AIV0" and e.stage=="SyncReturns")),
                     latest_aiv1_us=us(max(e.start_cycle for e in ev if e.lane=="AIV1" and e.stage=="SyncReturns")),
                     max_aiv0_service_us=max(service))
            results.append(t)
        except Exception as exc:
            raise ValueError(f"rank={rank} step={step}: {exc}") from exc
    return dict(rank=rank, outgoing=outgoing, excluded=results[:5], details=results[5:])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dx-stride", action="store_true", help="Require paired local reads on all eligible dX stripes")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(json.dumps(list(pool.map(check,range(8),[args.dx_stride]*8)),indent=2))
