"""Offline checks for the balanced EP2 and EP8 cases in ep8_urma.sh."""
import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import timer

WEIGHTS = 8 * 3 * 3584 * 1792


def payload_bytes(world):
    if world not in (2, 8):
        raise ValueError("Expected balanced EP2 or EP8")
    remote_rows = 4096 * 8 * (world - 1) // world
    return WEIGHTS * 33 // 32 + WEIGHTS * 4 + remote_rows * (2 * 3584 * 33 // 32 + 3584 * 2 + 4)


def verify(directory, ranks):
    """Order on the device stream, plus host APIs following HCCL initialization."""
    for rank, summary in enumerate(ranks):
        folder, = (directory / "profiles").glob(f"rank{rank:04d}_*")
        path, = folder.rglob("op_summary*.csv")
        with path.open(encoding="utf-8-sig") as f:
            data = sorted(csv.DictReader(f), key=lambda r: float(r["Task Start Time(us)"]))
        exp = [r for r in data if r["OP Type"] == "Exp"]
        kernels = [r for r in data if "mega_moe_grad_impl" in r["Op Name"]]
        ar, = [r for r in data if "allreduce" in r["OP Type"].lower()]
        assert len(exp) == 20 and len(kernels) == 30
        assert float(ar["Task Start Time(us)"]) < float(exp[0]["Task Start Time(us)"])
        stream = [r for r in data if r["Stream ID"] == exp[0]["Stream ID"]]
        idx = stream.index(exp[0])
        assert stream[idx:idx+50] == exp + kernels
        samples = [float(r["Task Duration(us)"]) for r in kernels]
        assert samples[5:] == summary["samples_us"]
        trace, = folder.rglob("msprof_*.json")
        events = json.loads(trace.read_text())
        end, = [float(e["ts"]) for e in events if e["name"].endswith("@aclrtLaunchHostFunc")]
        api, = [e for e in events if e["name"].endswith("OpType::ALLREDUCE")]
        dispatch = float(api["ts"])
        submitted = dispatch + float(api["dur"])
        collective, = [float(e["ts"]) for e in events if e["name"].startswith("hcom_allReduce_")]
        calls = [e for e in events if "Synchronize" in e["name"] and dispatch <= float(e["ts"]) < end]
        # The host may enter its one device sync before the queued device
        # AllReduce begins. Only classify streams inside HCCL setup as init.
        sync, = [e for e in calls if "aclrtSynchronizeDevice" in e["name"]]
        link_sync = [e["name"] for e in calls if "aclrtSynchronizeStream" in e["name"]
                     and float(e["ts"]) < min(submitted, collective)]
        assert len(calls) == len(link_sync) + 1
        start = float(sync["ts"])
        assert start >= submitted
        span = [e["name"] for e in events if start < float(e.get("ts", 0)) < end]
        assert span.count("AscendCL@aclnnExp") == 20
        assert not [n for n in span if "Synchronize" in n or n.endswith(("@aclrtMemcpy", "@aclrtMemset"))]
        yield dict(rank=rank, stream=exp[0]["Stream ID"], allreduce=1, exp=len(exp),
                   init_stream_sync=link_sync, device_sync=1,
                   duration_us=samples, sync_to_callback_us=end-start)


def inspect(path):
    raw = np.load(path, mmap_mode="r")
    assert len(raw) == 30
    rank = int(path.stem[4:])
    result = []
    for step, a in enumerate(raw, 1):
        assert (a[:, 0, 1] <= a.shape[1]-2).all() and (a[:, 1, 3] == 0).all()
        assert (a[:, 1, 0] == rank).all()
        if step <= 5:
            continue
        t0 = a[:, 0, 2].min()
        end = (a[:, 0, 3].max()-t0)/1000
        idx, entry = np.nonzero(np.arange(a.shape[1]-2) < a[:, 0, 1, None])
        start, stop, tag, xy = a[idx, entry+2].T
        stage = tag & (timer.ISSUE-1)
        names = {v:k for k,v in timer.NAMES.items()}
        cache = stage == names["PairCache"]
        cache_rows = None
        if cache.any():
            assert sorted(idx[cache]) == list(range(2, len(a), 3))
            assert len(set(xy[cache])) == 1
            entry_xy = int(xy[cache][0])
            assert entry_xy & 0xffffffff == rank ^ 1
            cache_rows = entry_xy >> 32
            assert 0 <= cache_rows <= 4096
        sy = stage == names["SyncReturns"]
        assert sy.sum() == len(a)
        arrival = np.empty(len(a))
        arrival[idx[sy]] = (start[sy]-t0)/1000
        lane = int(np.argmax(arrival))
        delta = (stop-start)/1000
        critical = (idx == lane) & (start < t0 + arrival[lane]*1000)
        def service(mask):
            counts = np.bincount(stage[mask], weights=delta[mask])
            return {timer.NAMES[k]:round(float(counts[k]), 3) for k in np.flatnonzero(counts)}
        def milestones(labels):
            mask = np.isin(stage, [names[n] for n in labels])
            if not mask.any():
                return None
            return [float((v-t0)/1000) for v in (start[mask].min(), np.median(stop[mask]), stop[mask].max())]
        splits = dict(weights=["WeightStage","WeightPost","WeightConfirm","OwnerTileW1","OwnerTileW2"],
                      dx=["UrmaDx","PutDx","DxCastStage","DxPrepare"], dw=["UrmaDw1","UrmaDw2","PutDw1","PutDw2"],
                      quiet=["UrmaDwQuiet"], fetch=["GetPair"], cube=["DownDgrad","GateUpDgrad","DownWgrad","GateUpWgrad"],
                      grad=["GateUpWgrad","DownWgrad"], reduce=["DwShardReduce","ReduceDw1","ReduceDw2"])
        comm = timer.LANES.index("AIV1")
        per_qp = []
        for core in range(len(a)//3):
            worker = 3*core + comm
            per_qp.append(dict(core=core, arrival_us=round(float(arrival[worker]), 3),
                               service_us=service((idx == worker) & (start < t0 + arrival[worker]*1000))))
        result.append(dict(step=step, rank=rank, kernel_us=end, lane=timer.LANES[lane%3], core=lane//3,
                           communication=per_qp, cache_rows=cache_rows,
                           arrival_us=float(arrival[lane]), tail_us=float(end-arrival[lane]),
                           latest=arrival.reshape(-1,3).max(0).tolist(), service_us=service(critical),
                           average_us={l:{k:v/(len(a)//3) for k,v in service(idx%3==i).items()}
                                       for i,l in enumerate(timer.LANES)},
                           timeline={k:milestones(v) for k,v in splits.items()}))
    return result


def analyze(directory):
    perf = json.loads((directory/"perf.json").read_text())
    ranks = perf["ranks"]
    world = len(ranks)
    payload = payload_bytes(world)
    assert [r["rank"] for r in ranks] == list(range(world))
    precision = json.loads((directory/"precision.json").read_text())
    cfg = precision["config"]
    assert cfg["ep"] == world
    assert (cfg["seq"],cfg["hidden"],cfg["ffn"],cfg["topk"],cfg["expert_per_rank"]) == (4096,3584,1792,8,8)
    assert cfg["routing_mode"] == "balanced" and cfg["flexbal"] and cfg["routes"] is None
    assert (cfg["seed"],cfg["shared_expert"],cfg["shared_weight"],cfg["save_shared_gate_up"]) == (
        20260825,"fused","mx",True)
    assert len(precision["ranks"]) == world and all(len(r["replica_experts"]) == 8 for r in precision["ranks"])
    assert all(r["slot_rows"] == [2048]*16 and r["bitwise_repeatable"] for r in precision["ranks"])
    with ProcessPoolExecutor(max_workers=world) as pool:
        workers = list(pool.map(inspect, [directory/"stamps"/f"rank{r}.npy" for r in range(world)]))
    worst = [max(row, key=lambda x:x["arrival_us"]) for row in zip(*workers)]
    data = dict(payload=payload, world=world, p50_us=perf["timing"]["p50_us"], p95_us=perf["timing"]["p95_us"],
                gbps=payload/perf["timing"]["p50_us"]/1000, last=Counter(v["lane"] for v in worst),
                latest=np.median([v["latest"] for v in worst],axis=0).round(1).tolist(),
                tail=round(median(v["tail_us"] for v in worst),1),
                timeline={k:np.median([v["timeline"][k] for v in worst],axis=0).round(1).tolist()
                          for k,t in worst[0]["timeline"].items() if t})
    for lane in timer.LANES:
        group = [v for v in worst if v["lane"] == lane]
        if group:
            totals = Counter()
            for v in group:
                totals.update(v["service_us"])
            data[lane] = {k:round(n/len(group),1) for k,n in totals.most_common(12)}
    if any(step["cache_rows"] is not None for rank in workers for step in rank):
        assert world == 2
        rows = [{step["cache_rows"] for step in rank} for rank in workers]
        assert all(len(values) == 1 and None not in values for values in rows)
        data["remote_prefix"] = [values.pop() for values in rows]
        data["cached_payload"] = payload - (16384 - np.mean(data["remote_prefix"])) * 7392
        data["cached_gbps"] = data["cached_payload"] / data["p50_us"] / 1000
    print(json.dumps(data, indent=2), flush=True)
    host = list(verify(directory, ranks))
    (directory/"analysis.json").write_text(json.dumps(dict(summary=data, workers=workers, host=host), indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    analyze(parser.parse_args().directory)
