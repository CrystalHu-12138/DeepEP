"""Run from a balanced USR-001 run root after all captures are offline."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import timer


def check_dx(e, rank, batch):
    # The balanced fixture sorts 256 rows per relative source within each slot.
    pe = (rank - e.x) % 8
    remote = pe != rank
    if (e.dx_batch != batch or e.peer_mask != (1 << pe if remote else 0)
            or e.remote_rows != (8 if remote else 0)
            or e.dx_submits != ((1 if batch else 8) if remote else 0)):
        raise ValueError(f"unexpected URMA dX run {e}")


def check_depth(events, credits=4):
    # Completion is a same-QP upper bound. Shared SQ CQEs can retire sooner.
    pending = [{} for _ in range(32)]
    overlapping = set()
    counts = [0] * 8
    quiets = pairs = peak = cycles = 0
    pull = any(e.stage == "PullPlan" for e in events)
    owner = "AIV1" if pull else "AIV0"
    for e in events:
        if e.lane != owner:
            if e.stage in (*timer.DW_PUTS, "UrmaDwQuiet"):
                raise ValueError("unexpected QP owner")
            continue
        active = pending[e.core]
        if e.stage == "DwOverlap":
            if (not pull or not active or e.x != sum(1<<p for p in active)
                    or e.y != sum(active.values()) or e.core in overlapping):
                raise ValueError("incorrect dW overlap")
            overlapping.add(e.core)
            continue
        if e.core in overlapping:
            if e.stage in ("DxCastStage","DxPostStage"):
                continue
            if e.stage not in ("PutDx","PutDp"):
                raise ValueError("dW overlap outside row send")
            overlapping.remove(e.core)
            continue
        if e.stage in timer.DW_PUTS:
            if (not e.issue or e.dw_peer == e.rank or not 0 <= e.dw_peer < 8 or
                    e.transport_stage != "Urma" + e.stage[3:] or
                    (sum(active.values()) >= credits if pull else 2 in active.values())):
                raise ValueError(f"bad dW submission {e}")
            active[e.dw_peer] = active.get(e.dw_peer, 0) + 1
            peak = max(peak, sum(active.values()))
        elif e.stage == "UrmaDwQuiet":
            if (e.issue or not 1 <= e.y <= (credits if pull else 2) or active.get(e.x) != e.y or
                    (not pull and e.y == 1 and 2 in active.values())):
                raise ValueError(f"unexpected dW completion {e}")
            del active[e.x]
            counts[e.x] += e.y
            quiets += 1
            pairs += e.y == 2
            cycles += e.end_cycle - e.start_cycle
        elif active and (not pull or e.stage in ("PutDx", "PutDp", "DxSubmit", "SyncReturns", "QpRelease")):
            raise ValueError(f"dW crossed task boundary {e}")
    if any(pending) or overlapping:
        raise ValueError("incomplete dW retirement")
    return dict(dw_quiets=quiets, paired=pairs, peak_outstanding=peak, quiet_core_cycles=cycles,
                completed_by_peer=counts)


def check_buffers(events, precast=False, pull=False):
    # A pair is indivisible on one QP. Its post-to-quiet interval is a
    # software opportunity, not evidence that the fabric remained busy.
    ready = {(e.stage, e.slot, e.x, e.y): e.end_cycle for e in events if e.stage == "DxReady"}
    dp = {(e.slot, e.x): e.end_cycle for e in events if e.stage == "ReduceDp"}
    made = {}
    attempts = set()
    used = set()
    costs = [0]*32
    for e in events:
        if e.stage != "DxPrecast":
            continue
        k = e.core, e.slot, e.x
        if not precast or k in attempts or e.lane != "AIV1":
            raise ValueError("unexpected or repeated dX precast")
        attempts.add(k)
        costs[e.core] += e.end_cycle - e.start_cycle
        if e.dx_precast:
            deps = [dp[e.slot,e.x]] + [ready["DxReady",e.slot,e.x,j] for j in range(4)]
            if max(deps) > e.start_cycle:
                raise ValueError("dX precast before producers")
            made[k] = e.end_cycle
    lanes = [[] for _ in range(32)]
    for e in events:
        if e.lane == ("AIV1" if pull else "AIV0"):
            lanes[e.core].append(e)
    pattern = [("DxPrepare",0), ("DxSubmit",0), ("DxPrepare",1), ("DxSubmit",1),
               ("PutDx",0), ("PutDx",1)]
    pairs = prepare = post = quiet = opportunity = 0
    by_core = []
    for lane in lanes:
        group = []
        overlap = 0
        for e in lane:
            if not group and e.dx_bank == -1:
                continue
            if (e.stage, e.dx_bank) != pattern[len(group)]:
                raise ValueError(f"dX QP crossed a boundary {e}")
            group.append(e)
            if len(group) < 6:
                continue
            a,b,c,d,u,v = group
            if (a.peer_mask == c.peer_mask or a.slot != c.slot or a.x + 1 != c.x or
                    any(p.end_cycle > q.start_cycle for p,q in zip(group,group[1:]))):
                raise ValueError("dX peer or bank order")
            for first,submitted,done in ((a,b,u),(c,d,v)):
                key = first.slot, first.x
                for t in (submitted,done):
                    if (t.slot,t.x) != key or t.peer_mask != first.peer_mask:
                        raise ValueError("dX endpoint mismatch")
                deps = [dp[key]] + [ready["DxReady",first.slot,first.x,j] for j in range(4)]
                if max(deps) > first.start_cycle:
                    raise ValueError("dX prepared before producers")
                if first.dx_precast != submitted.dx_precast:
                    raise ValueError("dX source changed between prepare and submit")
                if first.dx_precast:
                    k = first.core, *key
                    if k in used or k not in made or made[k] > first.end_cycle:
                        raise ValueError("dX precast not available or reused")
                    used.add(k)
                prepare += first.end_cycle - first.start_cycle
                post += submitted.end_cycle - submitted.start_cycle
                quiet += done.end_cycle - done.start_cycle
            overlap += c.end_cycle - c.start_cycle
            pairs += 1
            group.clear()
        if group:
            raise ValueError("unfinished dX pair")
        opportunity += overlap
        by_core.append(overlap)
    return dict(precast_scans=len(attempts), precast_hits=len(used), precast_unused=len(made)-len(used),
                precast_cycles=costs, precast_hits_by_core=[sum(k[0] == c for k in used) for c in range(32)],
                dx_pairs=pairs, dx_prepare_cycles=prepare, dx_submit_cycles=post, dx_quiet_cycles=quiet,
                dx_overlap_candidate_cycles=opportunity, dx_overlap_by_core=by_core)


def check_wide(events, replicas):
    timer.check_dw_returns(events, 3584, 1792, replicas, expected_groups={"PutDw1":8, "PutDw2":4})
    counts = [0,0]
    lanes = [0]*32
    by_peer = [0]*8
    pending = {}
    confirmed = []
    origin = min(e.start_cycle for e in events)
    columns = {}
    for e in events:
        if e.stage in ("GateUpWgrad", "DownWgrad") and e.slot in replicas:
            k = ("PutDw1" if e.stage=="GateUpWgrad" else "PutDw2", e.slot, e.x)
            col = columns.setdefault(k,{})
            if e.lane!="AIC" or not e.issue or not 0<=e.y<14 or e.y in col:
                raise ValueError("invalid Wgrad column")
            col[e.y]=e.end_cycle
    if len(columns)!=336 or any(len(c)!=14 for c in columns.values()):
        raise ValueError("incomplete Wgrad producers")
    for e in events:
        if e.stage in timer.DW_PUTS:
            down = e.stage=="PutDw2"
            if (e.dw_workers != (8 if down else 4) or
                    max(columns[e.stage,e.slot,e.x].values()) > e.start_cycle):
                raise ValueError("wrong dW worker count or premature issue")
            counts[down]+=1
            lanes[e.core]+=not down
            pending.setdefault((e.core,e.dw_peer),[]).append(1792*1024//e.dw_workers)
        elif e.stage=="UrmaDwQuiet":
            sizes=pending.pop((e.core,e.x),[])
            if len(sizes)!=e.y:
                raise ValueError("quiet count mismatch")
            by_peer[e.x]+=sum(sizes)
            confirmed.append((e.end_cycle,sum(sizes)))
    expected=[77070336*list(replicas.values()).count(p) for p in range(8)]
    if pending or counts!=[896,896] or lanes!=[28]*32 or by_peer!=expected:
        raise ValueError("invalid wide dW coverage")
    total=sum(by_peer)
    markers={}
    done=0
    for end,n in sorted(confirmed):
        done+=n
        for pct in (90,100):
            if done*100>=total*pct:
                markers.setdefault(pct,(end-origin)/timer.CYCLES_PER_US)
    return dict(dw_bytes=total, dw1_writes=counts[0], dw2_writes=counts[1],
                dw_confirmed_bytes_by_peer=by_peer, dw_confirmed_us=markers)


def check_split(events, rank, outgoing, replicas, admit=False):
    # Physical writer masks, never timestamps from another device.
    rows = 255 ^ (1 << rank)
    targets = sum(1 << p for p in set(replicas.values()))
    owners = sorted(outgoing, key=outgoing.get)
    lanes = {}
    for e in events:
        lanes.setdefault((e.core, e.lane), []).append(e)
    if len(lanes) != 96:
        raise ValueError("missing split lane")
    def one(seq, stage):
        found = [e for e in seq if e.stage == stage]
        if len(found) != 1:
            raise ValueError(f"expected one {stage}")
        return found[0]
    leader = lanes[0,"AIV0"]
    plan = one(leader,"ReturnPlan")
    dw = one(leader,"PublishDw")
    dx = one(leader,"PublishDx")
    if ((plan.x,plan.y)!=(rows,targets) or (dw.x,dx.x)!=(targets,rows) or dw.y!=dx.y
            or one(leader,"SyncPlan").end_cycle > plan.start_cycle
            or plan.end_cycle > one(leader,"SyncReturns").start_cycle
            or dx.start_cycle < dw.end_cycle):
        raise ValueError("return publication mask or order")
    planner = lanes[0,"AIV1"]
    reuse = one(planner,"CheckReuse")
    release = one(leader,"ReleaseLocal")
    if (release.x or release.y!=dw.y or
            not one(leader,"JoinReturns").end_cycle<=release.start_cycle<=release.end_cycle<=one(leader,"SyncRetire").start_cycle):
        raise ValueError("invalid local release")
    extra = dict(single_admit=admit)
    if admit:
        packet = one(events,"SealRoutes")
        vote = one(events,"Admit")
        if (any(e.stage in ("SyncRoutes","PlanSnapshot") for e in events)
                or reuse.x!=1<<rank or reuse.y!=((dw.y-1)&0xffffffff)
                or (packet.x,packet.y)!=(reuse.y&1,dw.y) or (vote.x,vote.y)!=(0,1)
                or not reuse.end_cycle<=packet.start_cycle<=packet.end_cycle<=one(planner,"SyncPlan").start_cycle):
            raise ValueError("invalid single-plan admission")
        gates = {key:one(seq,"SyncPlan") for key,seq in lanes.items()}
        bound = [one(lanes[p,"AIV0"],"SealLimit") for p in range(8)]
        binds = [one(lanes[c,"AIV1"],"BindRows") for c in range(32)]
        if (sum(e.stage=="SealLimit" for e in events)!=8 or sum(e.stage=="BindRows" for e in events)!=32
                or any(e.issue or (e.x,e.y)!=(c,32) or e.start_cycle<one(lanes[c,"AIV1"],"MakePair").end_cycle
                       or e.end_cycle>one(lanes[c,"AIV1"],"ClearQueues").start_cycle for c,e in enumerate(binds))
                or max(e.end_cycle for e in binds)>min(e.start_cycle for e in bound)
                or any((e.x,e.y)!=(p,4096) or e.end_cycle>gates[p,"AIV0"].start_cycle for p,e in enumerate(bound))
                or max(e.end_cycle for e in bound)>reuse.start_cycle):
            raise ValueError("incomplete bitmap, wrong token bound or premature publication")
        extra.update(bind_workers=len(binds), seal_limits=[e.y for e in bound],
                     bind_cycles=max(e.end_cycle-e.start_cycle for e in binds),
                     seal_limit_cycles=max(e.end_cycle-e.start_cycle for e in bound),
                     seal_gap_cycles=gates[0,"AIV0"].start_cycle-one(leader,"MakePair").end_cycle)
        offsets = set()
        for (core,lane),seq in lanes.items():
            use = one(seq,"UsePlan")
            if ((use.x&511)!=(vote.y|packet.x<<1) or gates[core,lane].end_cycle>use.start_cycle
                    or use.end_cycle>one(seq,"SyncReturns").start_cycle
                    or ((core,lane)==(0,"AIV0") and plan.end_cycle>use.start_cycle)):
                raise ValueError(f"wrong plan at rank={rank}, core={core}, lane={lane}")
            offsets.add((use.y<<32)|(use.x&~511))
            if lane=="AIC":
                continue
            pair = one(seq,"MakePair")
            if (pair.issue or (pair.x,pair.y)!=(2*core+int(lane=="AIV1"),64)
                    or pair.end_cycle>gates[core,lane].start_cycle):
                raise ValueError("incomplete input bank before admission")
        if len(offsets)!=1 or not all(offsets):
            raise ValueError("different Pair addresses across lanes")
        extra.update(plan_lanes=len(lanes), pair_offset=offsets.pop())
        seals = [one(lanes[p,"AIV0"],"GetSeal") for p in range(8)]
        lengths = one(leader,"ExchangeLengths")
        bind = one(leader,"BindPlan")
        status = one(leader,"ExchangeStatus")
        if (sum(e.stage=="GetSeal" for e in events)!=8
                or any((s.x,s.y)!=(p,packet.x) or gates[p,"AIV0"].end_cycle>s.start_cycle
                       or s.end_cycle>lengths.start_cycle for p,s in enumerate(seals))
                or not lengths.end_cycle<=bind.start_cycle<=bind.end_cycle<=vote.start_cycle
                or not vote.end_cycle<=status.start_cycle<=status.end_cycle<=plan.start_cycle):
            raise ValueError("missing, stale or premature seal")
        extra.update(admit_bank=packet.x, admit_seals=len(seals), admit_status=vote.x,
                     admit_owner=vote.y, admit_cycles=plan.end_cycle-gates[0,"AIV0"].end_cycle)
    else:
        packet = one(planner,"PlanSnapshot")
        if (reuse.x!=255 or reuse.y!=((dw.y-2)&0xffffffff) or packet.x!=255 or packet.y or
                not one(planner,"SyncRoutes").end_cycle<=reuse.start_cycle<=reuse.end_cycle<=packet.start_cycle
                or packet.end_cycle>one(planner,"SyncPlan").start_cycle):
            raise ValueError("invalid local reuse or stale plan")
    wait_dw = wait_dx = 0
    for key, seq in lanes.items():
        local = one(seq,"SyncReturns")
        join = one(seq,"JoinReturns")
        retire = one(seq,"SyncRetire")
        if (not local.end_cycle <= join.start_cycle <= join.end_cycle <= retire.start_cycle
                or any(e.end_cycle>local.start_cycle for e in seq if e.stage in
                       (*timer.DW_PUTS,"UrmaDwQuiet","PutDx","PutDp","DxSubmit"))):
            raise ValueError("unfinished local writers or premature reuse")
        if key[1]=="AIC":
            continue
        tail = [e for e in seq if e.stage in ("WaitDw","ReduceDw1","ReduceDw2","WaitDx","GatherDp","Combine")]
        if len(tail)!=3*len(owners)+3 or tail[0].start_cycle < local.end_cycle or tail[-1].end_cycle>join.start_cycle:
            raise ValueError("missing split consumer")
        if key==(0,"AIV0") and not local.end_cycle<=dw.start_cycle<=dx.end_cycle<=tail[0].start_cycle:
            raise ValueError("wait before publication")
        for i,home in enumerate(owners):
            wait,a,b = tail[3*i:3*i+3]
            if ((wait.stage,a.stage,b.stage)!=("WaitDw","ReduceDw1","ReduceDw2")
                    or (wait.slot,wait.x,wait.y)!=(home,1<<outgoing[home][0],dw.y)
                    or (a.slot,a.x,b.slot,b.x)!=(home,i,home,i)
                    or not wait.end_cycle<=a.start_cycle<=a.end_cycle<=b.start_cycle):
                raise ValueError("early or reordered dW consumer")
            wait_dw += wait.end_cycle-wait.start_cycle
        wait,gather,combine=tail[-3:]
        if ((wait.stage,gather.stage,combine.stage)!=("WaitDx","GatherDp","Combine")
                or (wait.x,wait.y)!=(rows,dx.y) or not wait.end_cycle<=gather.start_cycle<=gather.end_cycle<=combine.start_cycle):
            raise ValueError("early dX/dP consumer")
        wait_dx += wait.end_cycle-wait.start_cycle
    return dict(**extra, reuse_epoch=reuse.y, release_epoch=release.y, reuse_targets=reuse.x,
                split_epoch=dw.y, dw_publish_mask=dw.x, dx_publish_mask=dx.x,
                dw_wait_mask=sum(1<<p for p in {p for p,j in outgoing.values()}), dx_wait_mask=rows,
                dw_wait_cycles=wait_dw, dx_wait_cycles=wait_dx, dw_waits=len(owners)*64, dx_waits=64)


def verify_epochs(result):
    if len(result)!=8 or any(len(rank)!=30 for rank in result):
        raise ValueError("incomplete split replay")
    stride=1 if result[0][0].get("single_admit") else 2
    previous=None
    offsets = {}
    for step in zip(*result):
        epoch=step[0]["split_epoch"]
        if previous is not None and epoch!=((previous+stride)&0xffffffff):
            raise ValueError("wrong return generation")
        previous_release=previous
        previous=epoch
        for dst,d in enumerate(step):
            if (d.get("single_admit",False)!=(stride==1) or d["split_epoch"]!=epoch or d["release_epoch"]!=epoch or
                    (previous_release is not None and d["reuse_epoch"]!=previous_release)):
                raise ValueError("generation mismatch")
            if stride==1:
                bank = (epoch-1)&1
                if (d["admit_bank"]!=bank or d["plan_lanes"]!=96 or d["admit_owner"]!=1
                        or offsets.setdefault(bank,d["pair_offset"])!=d["pair_offset"]
                        or offsets.get(1-bank)==d["pair_offset"]):
                    raise ValueError("different plan mode or Pair bank across ranks or generations")
            for kind in ("dw","dx"):
                incoming=sum(1<<p for p,s in enumerate(step) if s[kind+"_publish_mask"]&(1<<dst))
                if incoming!=d[kind+"_wait_mask"]:
                    raise ValueError("unmatched publication")


def audit(events, ranks, rank, batch=True, dual=False, buffered=False, admit=True, precast=False):
    outgoing = {}
    for peer, record in enumerate(ranks):
        for j, expert in enumerate(record["replica_experts"]):
            if expert // 8 == rank:
                if expert % 8 in outgoing or peer == rank:
                    raise ValueError("not a unique owner plan")
                outgoing[expert % 8] = (peer, j)
    replicas = {8 + j: expert // 8 for j, expert in enumerate(ranks[rank]["replica_experts"])}
    rows = ranks[rank]["slot_rows"]
    if len(outgoing) != 8 or len(replicas) != 8 or len(rows) != 16 or sum(rows) != 32768:
        raise ValueError("not the balanced EP8 workload")
    geometry = check_wide(events, replicas)
    timer.check_home_ack(events, rows=rows, workers=32)
    timer.validate_dx_returns(events, rows=rows, workers=32, hidden=3584, stride=True)
    timer.check_ownerpack(events, local=8, workers=32, hidden=3584, intermediate=1792,
                          outgoing=outgoing, incoming=range(8))
    detail = check_depth(events) if dual else {}
    detail.update(geometry)
    detail.update(check_split(events, rank, outgoing, replicas, admit))
    if dual:
        expected = [224 * list(replicas.values()).count(peer) for peer in range(8)]
        if detail["completed_by_peer"] != expected:
            raise ValueError("incomplete peer coverage")
    elif any((e.stage in timer.DW_PUTS and e.issue) or e.stage == "UrmaDwQuiet" for e in events):
        raise ValueError("use --urdw for paired dW traces")
    detail.update(check_buffers(events, precast))
    if precast:
        expected = {(c,s,b) for c in range(32) for s in range(8) for b in range(rows[s]//256)
                    if sum(rows[:s])//256+b < 62}
        finish = {e.core:e.start_cycle for e in events if e.stage == "SyncReturns" and e.lane == "AIV1"}
        scans = [e for e in events if e.stage == "DxPrecast"]
        if {(e.core,e.slot,e.x) for e in scans} != expected or any(
                e.end_cycle > finish[e.core] or (e.dx_precast and not e.x) for e in scans):
            raise ValueError("wrong precast coverage, peer or synchronization")
        origin = min(e.start_cycle for e in events if e.stage == "Kernel")
        detail.update(aiv1_sync_start=[finish[c]-origin for c in range(32)],
                      last_dx=max(e.end_cycle for e in events if e.stage == "PutDx")-origin)
    if buffered and not detail["dx_pairs"]:
        raise ValueError("no buffered dX observed")
    dx = dw = weights = get = submits = 0
    ends = {}
    sync = {}
    for e in events:
        if e.rank != rank:
            raise ValueError("rank mismatch")
        if e.stage == "GetPair":
            if e.transport_stage or e.lane != "AIV0":
                raise ValueError("Dispatch changed")
            get += 1
        if e.stage == "SyncReturns" and e.lane == "AIV0":
            sync[e.core] = e.start_cycle
        if e.stage in ("PutDw1", "PutDw2", "PutDx"):
            if e.assisted or e.transport_stage != "Urma" + e.stage[3:] or e.dw_continued:
                raise ValueError(f"unexpected transport {e}")
            ends[e.core] = max(ends.get(e.core, 0), e.end_cycle)
            if e.stage == "PutDx":
                check_dx(e, rank, batch)
                submits += e.dx_submits
                dx += e.remote_rows
            else:
                dw += 1
        if e.stage in ("UrmaW1", "UrmaW2"):
            weights += len(range(e.core, 392 if e.stage == "UrmaW1" else 196, 32))
    if (get, weights, dw, dx) != (4096, 4704, 1792, 28672):
        raise ValueError(f"unexpected GetPair/weight/dW/dX counts {get, weights, dw, dx}")
    if batch and submits != 3584:
        raise ValueError("unexpected dX submission count")
    if len(ends) != 32 or any(ends[i] > sync[i] for i in range(32)):
        raise ValueError("missing or late completion")
    return dict(get_mte=get, weight_bytes=weights*33792, dx_bytes=dx*7168,
                dx_batch=batch, dx_submits=submits, dx_writes=dx, **detail)


def check(rank, batch=True, dual=False, buffered=False, admit=True, precast=False):
    ranks = json.loads(Path("precision/precision.json").read_text())["ranks"]
    stamps = np.load(f"timer/rank{rank}.npy", mmap_mode="r", allow_pickle=False)
    if len(stamps) != 30:
        raise ValueError("expected 30 launches")
    return [dict(rank=rank, step=i, **audit(timer.decode(raw), ranks, rank, batch, dual, buffered, admit, precast))
            for i, raw in enumerate(stamps, 1)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dx-immediate", action="store_true", help="check the original per-row submission build")
    parser.add_argument("--urdw", action="store_true", help="verify dW paired submission and quiet")
    parser.add_argument("--urdxbuf", action="store_true", help="require buffered dX in every balanced capture")
    parser.add_argument("--no-admit", action="store_true", help="audit the two-barrier control")
    parser.add_argument("--urprepdx", action=argparse.BooleanOptionalAction, default=None,
                        help="audit AIV1 precast attempts and AIV0 hits (default with --urdxbuf)")
    args = parser.parse_args()
    batch = not args.dx_immediate
    if args.urprepdx is None:
        args.urprepdx = args.urdxbuf
    with ProcessPoolExecutor(max_workers=4) as pool:
        result=list(pool.map(check, range(8), [batch]*8, [args.urdw]*8, [args.urdxbuf]*8, [not args.no_admit]*8, [args.urprepdx]*8))
    verify_epochs(result)
    print(json.dumps(result, indent=2))
