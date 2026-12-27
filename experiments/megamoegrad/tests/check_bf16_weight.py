"""950 DT correctness only. Check shared W1/W2 BF16 packers and completion events."""

import argparse
import ctypes as ct
from pathlib import Path
import sys

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from timer import BF16_WEIGHT, decode  # noqa: E402


def cases():
    for down, lines in ((False, 3584), (True, 1792)):
        yield "random", down, torch.randn(lines, 3584).bfloat16()
    # Exercise nonsquare W1 with an uneven number of tasks per worker.
    yield "wide", False, (torch.randn(768, 1536) * torch.exp2(torch.randint(-100, 101, (768, 1536)).float())).bfloat16()
    # 32 independent K values per group. Exercise the 448 carry and both RNE parities.
    ties = torch.tensor([448, 1.0625, 1.1875, 2**-10, 3 * 2**-10, 0, 2**-126, 0.0146484375])
    x = torch.stack((ties, -ties), dim=1).flatten().repeat(512, 32)
    x[:, ::128] = 450
    x[::7] = -0.0
    yield "ties", True, x.bfloat16()
    peak = torch.arange(32768, dtype=torch.int32).clamp_max(0x7F7F).short().view(torch.bfloat16)
    x = torch.zeros(32768, 32, dtype=torch.bfloat16)
    x[:, 0] = peak
    x[:, 1] = -peak
    yield "peaks", True, x.reshape(1024, 1024)


def compare(run, name, down, x, workers):
    lines, depth = x.shape
    src = x.contiguous().npu()
    reference = torch.full((lines * depth // 32768, 256 * 132), 85, dtype=torch.uint8, device="npu")
    actual = torch.full_like(reference, 170)
    trace = torch.zeros((3 * workers, 4, 4), dtype=torch.int64, device="npu")
    rc = run(
        torch.npu.current_stream().npu_stream,
        src.data_ptr(),
        reference.data_ptr(),
        actual.data_ptr(),
        trace.data_ptr(),
        lines,
        depth,
        workers,
        down,
    )
    if rc:
        raise RuntimeError(f"bf16_weight_probe returned {rc}")
    stage = "PackW2" if down else "PackW1"
    events = [e for e in decode(trace.cpu()) if e.stage != "Kernel"]
    assert [(e.core, e.x) for e in events] == [(c, path) for c in range(workers) for path in (0, BF16_WEIGHT)]
    assert all(e.stage == stage and e.lane == "AIV1" and e.slot == -1 and not e.issue for e in events)
    a, b = reference.cpu(), actual.cpu()
    diff = a != b
    data = int(diff[:, :32768].sum())
    scales = int(diff[:, 32768:].sum())
    print(f"{name} {stage} {lines}x{depth} MX={data} SF={scales}")
    if data or scales:
        for tile, offset in diff.nonzero()[:4].tolist():
            print(f"  {tile=} {offset=} simt={int(a[tile, offset])} simd={int(b[tile, offset])}")
    return data + scales


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cores", type=int, default=32)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.manual_seed(47)
    run = ct.CDLL(str(args.library.resolve())).bf16_weight_probe
    run.argtypes = [ct.c_void_p] + [ct.c_uint64] * 4 + [ct.c_uint32] * 4
    if sum(compare(run, name, down, x, args.cores) for name, down, x in cases()):
        raise SystemExit("Shared BF16 weights differ from SIMT")


if __name__ == "__main__":
    main()
