"""950 DT correctness only. Compare saved BF16 ActivationGrad, both Z layouts and dP."""

import argparse
import ctypes as ct
import math
from pathlib import Path
import sys

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from timer import decode  # noqa: E402


def check_trace(trace, stripes, shared, limit):
    events = [e for e in decode(trace) if e.stage != "Kernel"]
    expected = []
    for simd in (False, True):
        for j in range(stripes):
            expected.append(("ActivationGrad", j, simd, not simd and math.isinf(limit)))
            if simd and not shared:
                expected.append(("GradDot", j, False, False))
            for h in range(2):
                for stage in ("PackZ", "PackZTokens"):
                    expected.append((stage, j + h * stripes, True, False))
        if not shared:
            expected.append(("ReduceDp", 1, False, False))
    assert [(e.stage, e.y, e.panel_simd, e.saved_full) for e in events] == expected
    assert all(e.grad8 == (e.stage == "ActivationGrad" and e.panel_simd) for e in events)
    assert all(e.lane == "AIV1" and e.slot == (-1 if shared else 0) and e.x == 0 and not e.issue for e in events)


def differences(name, pair):
    a, b = pair.contiguous().unbind()
    if a.dtype == torch.float32:
        a, b = a.view(torch.int32), b.view(torch.int32)
    diff = a != b
    count = int(diff.sum())
    if count:
        for index in diff.nonzero()[:3].tolist():
            at = tuple(index)
            print(f"  {name} {at} simt={int(a[at])} simd={int(b[at])}")
    return count


def compare(run, width, limit, shared):
    stripes = width // 256
    gate = (torch.randn(256, 2 * width) * 4).bfloat16()
    du = torch.randn(256, width) * torch.exp2(torch.randint(-5, 6, (256, width)).float())
    prob = torch.rand(256)
    prob[::17] = 0
    prob[1::17] = 1
    # Keep the rest of each stripe random. Include signed zero and both clamp edges.
    edges = torch.tensor([-1.0, 1.0, -0.0, 0.0, -1.0078125, 1.0078125, -90.0, 90.0])
    gate.view(256, 2, stripes, 256)[:, 0, :, :8] = edges
    gate.view(256, 2, stripes, 256)[:, 1, :, :8] = -edges
    g, d = gate.npu(), du.npu()
    p = None if shared else prob.npu()
    dp = torch.stack([torch.full((stripes + 1, 256), v) for v in (-17.0, 17.0)]).npu()
    z = torch.stack([torch.full((stripes, 2, 256, 256), v) for v in (-7.0, 7.0)]).npu()
    shape = (stripes, 2, 2, 2, 256 * 132)  # stripe, Gate/Up, row/token, K half, bytes
    packed = torch.stack([torch.full(shape, v, dtype=torch.uint8) for v in (85, 170)]).npu()
    trace = torch.zeros((3, 11 * stripes + 4, 4), dtype=torch.int64, device="npu")
    rc = run(
        torch.npu.current_stream().npu_stream,
        g.data_ptr(),
        0 if shared else p.data_ptr(),
        d.data_ptr(),
        dp.data_ptr(),
        z.data_ptr(),
        packed.data_ptr(),
        trace.data_ptr(),
        width,
        limit,
    )
    if rc:
        raise RuntimeError(f"activation_grad_probe returned {rc}")

    # Blocking transfers belong only to this standalone correctness check.
    check_trace(trace.cpu(), stripes, shared, limit)
    dp, z, packed = dp.cpu(), z.cpu(), packed.cpu()
    counts = {}
    if shared:
        counts["dP_writes"] = int((dp[0] != -17).sum()) + int((dp[1] != 17).sum())
    else:
        counts["partial"] = differences("partial", dp[:, :-1])
        counts["dP"] = differences("dP", dp[:, -1])
    for h, name in enumerate(("Gate", "Up")):
        counts[name] = differences(name, z[:, :, h])
    for i, name in enumerate(("row", "token")):
        mx = packed[:, :, :, i]
        counts[name + "_MX"] = differences(name + "_MX", mx[..., :32768])
        counts[name + "_SF"] = differences(name + "_SF", mx[..., 32768:])
    print(f"{width=} {limit=} {shared=}", *(f"{k}={v}" for k, v in counts.items()))
    return sum(counts.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.manual_seed(args.seed)
    run = ct.CDLL(str(args.library.resolve())).activation_grad_probe
    run.argtypes = [ct.c_void_p] + [ct.c_uint64] * 7 + [ct.c_uint32, ct.c_float]
    bad = sum(
        compare(run, width, limit, shared)
        for width in (256, 1792)
        for shared in (False, True)
        for limit in (math.inf, 1.0, 2.71828)
    )
    if bad:
        raise SystemExit("ActivationGrad differs from SIMT")


if __name__ == "__main__":
    main()
