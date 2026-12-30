"""Reconstruct producer to consumer gaps on the latest rank in each EP8 Timer step."""
import json
import sys
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import timer

ORDER = [-1, *range(8, 16), *range(8)]
STAGES = ("GetPair", "PackDyTokens", "PackW2", "DownDgrad", "PackUTokens", "DownWgrad",
          "PackW1", "ActivationGrad", "PackZTokens", "GateUpDgrad", "DxReady", "PutDx",
          "GateUpWgrad", "LocalDwDone", "PutDw1")
EDGES = ("get-pack", "pack-c3", "c3-grad", "z-c5", "c5-ready", "ready-dx", "dw-put")


def overlap(events, origin, workers):
    # Non-nested issue/service intervals. A timestamp in a communication
    # function does not prove that its QP was continuously on the wire.
    roles = (("DownDgrad","GateUpDgrad","Recompute"), ("DownWgrad","GateUpWgrad"),
             ("ActivationGrad","GradDot","PackZ","PackZTokens"),
             ("PutDx","DxPrepare","DxSubmit","DxCastStage","DxPostStage","PutDw1","PutDw2","UrmaDwQuiet"))
    role = {k:i for i,group in enumerate(roles) for k in group}
    edges = [(e.start_cycle, e.end_cycle, role[e.stage]) for e in events
             if e.stage in role and (e.slot >= 0 or e.stage == "UrmaDwQuiet")]
    starts, ends, which = np.array(edges).T
    times, inverse = np.unique(np.concatenate((starts, ends)), return_inverse=True)
    derivative = np.zeros((len(times), len(roles)), dtype=np.int32)
    np.add.at(derivative, (inverse[:len(starts)],which), 1)
    np.add.at(derivative, (inverse[len(starts):],which), -1)
    active = np.cumsum(derivative, axis=0)[:-1]
    assert active.min() >= 0 and active.max() <= workers
    dt = np.diff(times) / 1000
    both = active[:, :2].min(axis=1)
    busy = dt @ active
    bins = np.arange(0, (times[-1]-origin)/1000+251, 250)
    # Integrate active core counts with exact intersections at bin edges.
    cum = np.vstack((np.zeros(len(roles)), np.cumsum(dt[:,None]*active,axis=0)))
    vals = np.array([np.diff(np.interp(bins,(times-origin)/1000,c))/250 for c in cum.T])
    return dict(matrix_both_us=round(float(dt[both>0].sum()),1),
                paired_pct=round(float(100*(dt@both)/min(busy[:2])),1),
                triple_us=round(float(dt[(active[:,:2].sum(1)>0) & (active[:,2]>0) & (active[:,3]>0)].sum()),1),
                last_us=[round(float((ends[which==i].max()-origin)/1000),1) for i in range(4)],
                core_bins=vals.round(2).tolist())


def matrix_cost(lanes, origin):
    """Routed AIC elapsed budget per team. Count issue and completion only once."""
    teams = defaultdict(list)
    for (lane, core), events in lanes.items():
        if lane != "AIC":
            continue
        split = next((e.x for e in events if e.stage == "MatrixTeam"), 0)
        key = ("D" if core < split else "W") if split else "all"
        teams[key].append(events)
    costs = {}
    kinds = {"DownDgrad":"d", "GateUpDgrad":"d", "Recompute":"d", "DgradDone":"d_wait",
             "DownWgrad":"w", "GateUpWgrad":"w", "LocalDwDone":"w_wait"}
    for key, team in teams.items():
        # An AIC can switch between shared and routed experts. Keep
        # interspersed shared work out of the directed routed totals.
        seqs = [[e for e in lane if e.slot >= 0 and e.stage in kinds] for lane in team]
        first = min(lane[0].start_cycle for lane in seqs)
        last = max(lane[-1].end_cycle for lane in seqs)
        scale = 1000 * len(team)
        totals = Counter()
        for seq in seqs:
            for e in seq:
                totals[kinds[e.stage]] += e.end_cycle - e.start_cycle
            assert all(a.end_cycle <= b.start_cycle for a,b in zip(seq,seq[1:]))
        issued = {k:round(totals[k]/scale,2) for k in sorted(set(kinds.values()))}
        span = (last-first)/1000
        other = span - sum(totals.values())/scale
        assert other >= 0
        costs[key] = dict(cores=len(team), start=(first-origin)/1000, end=(last-origin)/1000,
                          span=span, other=round(other,2), **issued)
    return costs


def analyze_one(args):
    root, r, step = args
    raw = np.load(root / "stamps" / f"rank{r}.npy", mmap_mode="r")[step-1]
    ev = timer.decode(raw)
    origin = min(e.start_cycle for e in ev if e.stage == "Kernel")
    slots = defaultdict(list)
    rows = defaultdict(list)
    cells = {}
    lanes = defaultdict(list)
    for e in ev:
        lanes[e.lane, e.core].append(e)
        if e.slot < -1:
            continue
        slots[e.slot,e.stage].append(e)
        rows[e.slot,e.stage,e.x].append(e)
        cells[e.slot,e.stage,e.x,e.y] = e
    waits = defaultdict(list)
    fix = [e for e in ev if e.stage == "DgradDone"]
    visible = defaultdict(list)
    for e in fix:
        visible[e.slot,e.x,e.y >> 16].append(e)
    timeline = {}
    replay = []
    def first(a):
        return min(e.start_cycle for e in a)
    def last(a):
        return max(e.end_cycle for e in a)
    def span(a):
        return [round((t-origin)/1000,2) for t in (first(a), last(a))] if a else None
    for s in ORDER:
        timeline[s] = {stage:span(slots[s,stage]) for stage in STAGES}
        if s < 0:
            continue
        def gap(label, done, consumers):
            waits[label].append((first(consumers)-done)/1000)
        for b in range(8):
            gap("get-pack", last(rows[s,"GetPair",b]), rows[s,"PackDy",b])
            pack = max(last(rows[s,t,b]) for t in timer.INPUT_PACKS if rows[s,t,b])
            gap("pack-c3", max(pack,last(slots[s,"PackW2"])), rows[s,"DownDgrad",b])
            for j in range(7):
                source = cells[s,"DgradDone" if fix else "DownDgrad",b,j]
                gap("c3-grad", source.end_cycle, [cells[s,"ActivationGrad",b,j]])
            z = max(last(rows[s,t,b]) for t in ("PackZ","PackZTokens","GradDot","ActivationGrad"))
            gap("z-c5", max(z,last(slots[s,"PackW1"])), rows[s,"GateUpDgrad",b])
            gap("c5-ready", last(visible[s,b,1] if fix else rows[s,"GateUpDgrad",b]), rows[s,"DxReady",b])
            send = rows[s,"DxPrepare",b] + rows[s,"DxCastStage",b]
            gap("ready-dx", last(rows[s,"DxReady",b]), send or rows[s,"PutDx",b])
        if s >= 8:
            for up in (0,1):
                ready = []
                for i in range(28 if up else 14):
                    done = [e for e in rows[s,"LocalDwDone",i] if e.y >> 16 == up]
                    if not done and i % 2:
                        done = [e for e in rows[s,"LocalDwDone",i-1] if e.wide_wgrad and e.y >> 16 == up]
                    ready.append(last(done))
                    gap("dw-put", ready[-1], rows[s,"PutDw1" if up else "PutDw2",i])
                puts = slots[s,"PutDw1" if up else "PutDw2"]
                replay.append(dict(slot=s, layer=1 if up else 2,
                                   row_lead=(max(ready)-min(ready))/1000,
                                   post_lead=(max(ready)-first(puts))/1000,
                                   early_pct=100*sum(e.start_cycle<max(ready) for e in puts)/len(puts)))
    # Subtract the union of instrumented intervals. This residual includes
    # uninstrumented FIX drain, queue scans, barrier overhead and idle time.
    idle = defaultdict(list)
    blocks = []
    for (owner,core), seq in lanes.items():
        stop, = [e.start_cycle for e in seq if e.stage == "SyncReturns"]
        start, = [e.end_cycle for e in seq if e.stage == "PullPlan"]
        cursor, label, slot = start, "PullPlan", -2
        total = 0
        for e in sorted(seq, key=lambda e:e.start_cycle):
            if e.stage == "Kernel" or e.end_cycle <= cursor or e.start_cycle >= stop:
                continue
            delta = (e.start_cycle-cursor)/1000
            if delta > 0:
                total += delta
                if delta > 20:
                    blocks.append((delta,owner,core,slot,label,e.slot,e.stage))
            cursor,label,slot = e.end_cycle,e.stage,e.slot
        idle[owner].append(total+(stop-cursor)/1000)
    # The last completion need not belong to the last produced row.
    # Separate the actual dependency of the tail send from the amount
    # of communication exposed after all routed producers have finished.
    dx = max((e for e in ev if e.stage == "PutDx"), key=lambda e:e.end_cycle)
    head = next((e for e in lanes[dx.lane,dx.core] if e.slot == dx.slot and e.x == dx.x
                 and e.stage in ("DxPrepare","DxCastStage")), dx)
    ready = last(rows[dx.slot,"DxReady",dx.x])
    all_ready = last([e for e in ev if e.stage == "DxReady"])
    dw_done = last([e for e in ev if e.stage == "LocalDwDone" and e.slot >= 0])
    def before_sync(stage):
        return max(e.end_cycle for e in ev if e.stage == stage)
    def us(value):
        return round((value - origin) / 1000, 2)
    tail = dict(core=dx.core, slot=dx.slot, block=dx.x, ready=us(ready),
                queued=(head.start_cycle-ready)/1000, sending=(dx.end_cycle-head.start_cycle)/1000,
                dx_done=us(dx.end_cycle), all_ready=us(all_ready), dw_done=us(dw_done),
                quiet=us(before_sync("UrmaDwQuiet")),
                after_ready=(dx.end_cycle-all_ready)/1000,
                after_matrices=(dx.end_cycle-max(dw_done,all_ready))/1000)
    assert tail["queued"] >= 0 and tail["after_ready"] >= 0
    return dict(rank=r, step=step, timeline=timeline, tail=tail, matrix=matrix_cost(lanes, origin),
                replay=replay,
                overlap=overlap(ev, origin, len(raw)//3),
                dgrad_done=len(fix), lead=sum(e.lead_c3 for e in ev),
                pack_tasks=Counter(e.core for e in ev if e.stage=="PackDy" and e.slot>=0),
                gaps={k:np.percentile(waits[k],[50,95,100]).round(1).tolist() for k in EDGES},
                residual={k:round(median(x),1) for k,x in idle.items()},
                longest={k:sorted([e for e in blocks if e[1]==k], reverse=True)[:3] for k in idle})


def summarize(root):
    data = json.loads((root/"analysis.json").read_text())
    worst = [max(group,key=lambda r:r["arrival_us"]) for group in zip(*data["workers"])]
    with ProcessPoolExecutor(max_workers=6) as pool:
        detail = list(pool.map(analyze_one,[(root,x["rank"],x["step"]) for x in worst]))
    print("critical ranks", Counter(x["rank"] for x in detail))
    for k in ("matrix_both_us", "paired_pct", "triple_us", "last_us"):
        print(k, np.median([x["overlap"][k] for x in detail],axis=0))
    print("tail", {k:round(median(x["tail"][k] for x in detail), 1)
                   for k in ("queued","sending","dx_done","all_ready","dw_done","quiet","after_ready","after_matrices")})
    for layer in (1, 2):
        rows = [y for x in detail for y in x["replay"] if y["layer"] == layer]
        print(f"dW{layer}", "first complete row lead / first post lead / early posts %",
              *(round(median(t[k] for t in rows),1) for k in ("row_lead","post_lead","early_pct")))
    for key, row in detail[0]["matrix"].items():
        print("matrix", key, {k:round(median(x["matrix"][key][k] for x in detail),1) for k in row})
    print("DgradDone",detail[0]["dgrad_done"],"C3 ahead",median(x["lead"] for x in detail),
          "input packs per core",Counter(detail[0]["pack_tasks"].values()))
    for l in timer.LANES:
        top = [x["longest"][l][0] for x in detail if x["longest"][l]]
        print(l,"residual",median(x["residual"][l] for x in detail),"largest gap",
              median(a[0] for a in top) if top else 0,Counter((a[4],a[6]) for a in top).most_common(3))
    for k in EDGES:
        print(k,np.median([x["gaps"][k] for x in detail],axis=0))
    print("slot",*STAGES)
    for s in ORDER:
        def stamp(t):
            v = [x["timeline"][s][t] for x in detail]
            return "%d-%d"%tuple(np.median(v,axis=0)) if all(v) else "-"
        print(s,*map(stamp,STAGES))
    (root/"pipeline.json").write_text(json.dumps(detail))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
