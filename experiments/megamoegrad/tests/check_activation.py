"""950 DT correctness only. Compare device SIMT/SIMD U and the downstream MX bytes."""

import argparse
import ctypes as ct
from pathlib import Path
import sys

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from timer import decode  # noqa: E402


def compare(run, width, j, limit, shared):
    gate = torch.randn(256, 2 * width).bfloat16()
    cols = slice(256 * j, 256 * (j + 1))
    up = slice(width + 256 * j, width + 256 * (j + 1))
    if width == 256:
        # Isolate sigmoid across all finite BF16 inputs, including both zeros.
        codes = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16).reshape(256, 256)
        gate[:, cols] = codes.masked_fill(~torch.isfinite(codes), 0)
        gate[:, up] = 1
    else:
        gate[:, cols] *= 8
        gate[:, up] *= 3
        gate[:, cols][:, :2] = torch.tensor([1.0, -1.0])
        gate[:, up][:, :2] = torch.tensor([-1.0, 1.0])
    prob = torch.rand(256)
    prob[::17] = 0
    g = gate.npu()
    p = None if shared else prob.npu()
    results = torch.stack([torch.full((256, 256), v) for v in (-7.0, 7.0)]).npu()
    packed = torch.stack([torch.full((4, 128 * 132), v, dtype=torch.uint8) for v in (85, 170)]).npu()
    trace = torch.zeros((3, 6, 4), dtype=torch.int64, device="npu")
    rc = run(
        torch.npu.current_stream().npu_stream,
        g.data_ptr(),
        0 if shared else p.data_ptr(),
        results.data_ptr(),
        packed.data_ptr(),
        trace.data_ptr(),
        width,
        j,
        limit,
    )
    if rc:
        raise RuntimeError(f"activation_probe returned {rc}")

    # These blocking reads are solely for the isolated correctness probe.
    events = [e for e in decode(trace.cpu()) if e.stage != "Kernel"]
    assert [(e.stage, e.panel_simd) for e in events] == [
        ("Activation", False),
        ("PackUTokens", True),
        ("Activation", True),
        ("PackUTokens", True),
    ]
    assert all(e.slot == (-1 if shared else 0) and e.y == j and e.x == 0 and not e.issue for e in events)
    u = results.cpu()
    mx = packed.cpu()
    where = (u[0].view(torch.int32) != u[1].view(torch.int32)).nonzero()
    diff = mx[0] != mx[1]
    data = int(diff[:, : 128 * 128].sum())
    scales = int(diff[:, 128 * 128 :].sum())
    print(f"{width=} {j=} {limit=} {shared=} FP32={len(where)} MX={data} SF={scales}")
    for r, c in where[:3].tolist():
        print(
            f"  ({r}, {c}) gate={float(gate[r, j * 256 + c])} up={float(gate[r, width + j * 256 + c])} "
            f"p={1.0 if shared else float(prob[r])} simt={float(u[0, r, c])} simd={float(u[1, r, c])}"
        )
    if data or scales:
        print("  MX [tile, byte]", diff.nonzero()[:3].tolist())
    return len(where) + data + scales


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.manual_seed(47)
    run = ct.CDLL(str(args.library.resolve())).activation_probe
    run.argtypes = [ct.c_void_p] + [ct.c_uint64] * 5 + [ct.c_uint32, ct.c_uint32, ct.c_float]
    bad = sum(
        compare(run, width, stripe, limit, shared)
        for width, stripe in ((256, 0), (1792, 0), (1792, 3), (1792, 6))
        for shared in (False, True)
        for limit in (float("inf"), 1.0, 2.71828)
    )
    if bad:
        raise SystemExit("Activation differs from SIMT")


if __name__ == "__main__":
    main()
