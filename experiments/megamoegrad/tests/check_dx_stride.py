"""Read/cast and routing diagnostic for two AIV lanes. All destinations are local."""

import argparse
import ctypes as ct
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import timer  # noqa: E402

GUARD = 4096
CASES = [(h, w, j) for h, w in ((3584, 32), (4096, 13), (256, 17)) for j in (True, False)]
LABELS = ("First", "Rest", "Whole")


def prepare(h, workers, joint):
    rng = np.random.default_rng(h + workers)
    data = rng.standard_normal((256, h)).astype("<f4")
    data[:, 0:4] = [1.00390625, -1.01171875, 0.0, -0.0]
    bits = data.view("<u4")
    gold = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
    dp = rng.integers(0, 256, (256, 4), dtype=np.uint8)
    dp[:2] = [[0, 0, 0, 128], [69, 35, 193, 127]]
    meta = np.zeros(128 + 4 * 256, dtype="<i4")
    meta[:2] = [0, 256]
    routes = meta[128:].reshape(256, 4)
    pitch = 256 * (4 * h + 32) + 2 * GUARD
    expected = np.full(pitch, 0xA5, dtype=np.uint8)
    for r in range(256):
        k = (r * 71 + 37) % 256
        peer, route = divmod(k, 128)
        routes[r] = [0, peer, route // 8, route % 8]
        base = GUARD + peer * 128 * (4 * h + 32)
        x = base + 4 * h * route
        expected[x : x + 2 * h] = gold[r].view(np.uint8)
        p = base + 128 * 4 * h + 32 * route
        if joint:
            expected[p : p + 4] = dp[r]
    return data, dp, meta, expected


def decode(raw, h, workers, joint):
    with patch.dict(timer.NAMES, {0x30200 + i: k for i, k in enumerate(LABELS)}):
        events = [e for e in timer.decode(raw) if e.stage != "Kernel"]
    expected = [
        (core, f"AIV{lane}", arm, stage, 0 if stage == "First" else h, 0 if stage == "First" else int(joint))
        for core in range(workers)
        for lane in (0, 1)
        for arm in (1, 2)
        for stage in LABELS
    ]
    if [(e.core, e.lane, e.slot, e.stage, e.x, e.y) for e in events] != expected or any(e.issue for e in events):
        raise ValueError("bad probe event sequence")
    return {
        f"{lane}_{arm}_{stage}_median_us": float(
            np.median([e.duration_us for e in events if (e.lane, e.slot, e.stage) == (lane, arm, stage)])
        )
        for lane in ("AIV0", "AIV1")
        for arm in (1, 2)
        for stage in LABELS
    }


def compare(actual, expected):
    report = []
    for i, row in enumerate(actual):
        bad = np.flatnonzero(row != expected)
        item = dict(lane=i // 4, rows=1 + (i // 2) % 2, pass_id=i % 2, differences=len(bad))
        if len(bad):
            first = int(bad[0])
            item.update(first=first, expected=int(expected[first]), actual=int(row[first]))
        report.append(item)
    return report


def main():
    import torch
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    run = ct.CDLL(str(args.library.resolve())).dx_stride_probe
    run.argtypes = [ct.c_void_p] + [ct.c_uint64] * 5 + [ct.c_uint32] * 3
    run.restype = ct.c_int
    for h, workers, joint in CASES:
        data, dp, meta, gold = prepare(h, workers, joint)
        x, p, r = [torch.from_numpy(t).npu() for t in (data, dp, meta)]
        out = torch.full((8, len(gold)), 0xA5, dtype=torch.uint8, device="npu")
        raw = torch.zeros((workers * 3, 8, 4), dtype=torch.int64, device="npu")
        rc = run(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            p.data_ptr() if joint else 0,
            r.data_ptr(),
            out.data_ptr() + GUARD,
            raw.data_ptr(),
            h,
            workers,
            len(gold),
        )
        if rc:
            raise RuntimeError(f"dx_stride_probe rc={rc}")
        checks = compare(out.cpu().numpy(), gold)
        info = dict(h=h, workers=workers, joint=joint, checks=checks, checked_per_pass=len(gold))
        try:
            info["diagnostic"] = decode(raw.cpu(), h, workers, joint)
        finally:
            print(json.dumps(info), flush=True)
        if any(x["differences"] for x in checks):
            raise ValueError("dX/dP payload or guard mismatch")


if __name__ == "__main__":
    main()
