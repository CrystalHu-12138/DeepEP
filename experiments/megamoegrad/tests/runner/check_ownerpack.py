"""From a completed EP8 run root: python3 check_ownerpack.py > ownerpack.json."""
import argparse
from collections import defaultdict
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path("src/experiments/megamoegrad").resolve()))
import timer


def check_tail(events, outgoing):
    """Matched diagnostics for both arms of the balanced EP8 experiment."""
    columns, returns, lanes = defaultdict(dict), defaultdict(list), defaultdict(list)
    producer = {"GateUpWgrad": "PutDw1", "DownWgrad": "PutDw2"}
    for e in events:
        if e.stage in producer and e.slot >= 8:
            col = columns[producer[e.stage], e.slot, e.x]
            if e.lane != "AIC" or not e.issue or not 0 <= e.y < 14 or e.y in col:
                raise ValueError("bad C4/C6 column")
            col[e.y] = e.end_cycle
        if e.stage in timer.DW_PUTS:
            returns[e.stage, e.slot, e.x].append(e)
        if e.lane != "AIC":
            lanes[e.core, e.lane].append(e)
    if len(returns) != 336 or columns.keys() != returns.keys():
        raise ValueError("missing C4/C6 producer")
    for key, group in returns.items():
        if (len(group) != 8 or len(columns[key]) != 14 or max(columns[key].values()) > min(e.start_cycle for e in group)
                or any(e.lane != "AIV0" or e.issue for e in group)):
            raise ValueError(f"invalid grouped transfer {key}")
    expected = [(stage, home, idx) for idx, home in enumerate(sorted(outgoing, key=outgoing.get))
                for stage in ("ReduceDw1", "ReduceDw2")]
    origin = min(e.start_cycle for e in events)
    tail = []
    for (core, lane), seq in lanes.items():
        sync, = [e for e in seq if e.stage == "SyncReturns"]
        retire, = [e for e in seq if e.stage == "SyncRetire"]
        consumed = [e for e in seq if e.stage in ("ReduceDw1", "ReduceDw2")]
        if ([(e.stage, e.slot, e.x) for e in consumed] != expected or sync.end_cycle > consumed[0].start_cycle
                or consumed[-1].end_cycle > retire.start_cycle):
            raise ValueError("unexpected reduction order or generation")
        if lane != "AIV0":
            continue
        dw = [e for e in seq if e.stage in timer.DW_PUTS]
        last = dw[-1].end_cycle
        rows = [e for e in seq if e.stage in ("PutDx", "PutDp") and e.start_cycle >= last]
        if last > sync.start_cycle or any(e.end_cycle > sync.start_cycle for e in rows):
            raise ValueError("late return")
        tail.append(dict(core=core, entry_us=(sync.start_cycle-origin)/timer.CYCLES_PER_US,
                         dw_us=sum(e.duration_us for e in dw), post_dw_us=(sync.start_cycle-last)/timer.CYCLES_PER_US,
                         trailing_puts=len(rows), trailing_service_us=sum(e.duration_us for e in rows),
                         first_gap_us=((rows[0].start_cycle if rows else sync.start_cycle)-last)/timer.CYCLES_PER_US))
    if len(lanes) != 64 or len(tail) != 32:
        raise ValueError("missing vector lanes")
    return sorted(tail, key=lambda t: -t["entry_us"])


def check(rank, stride=False, home_ack=False):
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
            t["tail"] = check_tail(ev, outgoing)
            timer.validate_dx_returns(ev,rows=[2048]*16,workers=32,hidden=3584,stride=stride)
            dx = timer.dx_stride_stats(ev,3584)
            stats = timer.row_return_stats(ev,3584)
            if (sum(x["rows"] for x in dx.values()) != 32768 or
                    sum(x["pairs"] for x in dx.values()) != (16384 if stride else 0) or
                    (stats["dx"],stats["dp"],stats["dx_bytes"],stats["dp_bytes"]) !=
                    (4096,4096,32768*7168,32768*4)):
                raise ValueError(f"invalid dX/dP plan {dx} {stats}")
            t.update(dx=dx, row_returns=stats)
            if home_ack:
                ack = timer.check_home_ack(ev,rows=[2048]*16,workers=32)
                if len(ack)!=32 or any(s["skipped"] for s in ack):
                    raise ValueError("missing balanced home acknowledgement")
                for row in t["tail"]:
                    s = ack[row["core"]]
                    if s["sync_us"] != row["entry_us"] or s["post_dw_us"] != row["post_dw_us"]:
                        raise ValueError("inconsistent home acknowledgement interval")
                t.update(ack=ack, last=max(ack,key=lambda s:s["sync_us"]),
                         confirmed=sum(s["confirmed"] for s in ack),
                         free_events=int(raw.shape[1]-2-max(raw[:,0,1])))
            elif any(e.stage in timer.ACK for e in ev):
                raise ValueError("unexpected home acknowledgement in control")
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
    parser.add_argument("--home-ack", action="store_true", help="Audit batched home dX+dP acknowledgements")
    parser.add_argument("--dx-stride", action="store_true", help="Require paired local reads on all eligible dX stripes")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(json.dumps(list(pool.map(check,range(8),[args.dx_stride]*8,[args.home_ack]*8)),indent=2))
