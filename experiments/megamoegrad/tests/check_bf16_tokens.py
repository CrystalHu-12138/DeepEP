"""950 DT correctness probe for shared BF16 X, independent of the performance runner."""

import argparse
import ctypes as ct
from pathlib import Path
import sys

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from timer import decode  # noqa: E402


def cases():
    for h in (256, 768, 3584, 4096):
        yield "random", torch.randn(256, h).bfloat16()
    # The 448 peak fixes the exponent. Exercise both tie parities and signed zero.
    ties = torch.tensor([448, 1.0625, 1.1875, 2**-10, 3 * 2**-10, 0, 2**-126, 0.0146484375])
    x = torch.stack((ties, -ties), dim=1).flatten().repeat(16)[:, None].repeat(1, 3584)
    x[:, ::4] = 0
    x[1::2, ::4] = -0.0
    x[0::32, 1::4] = 450
    yield "ties", x.bfloat16()
    # Each finite BF16 magnitude is a peak for one 32-token group.
    peak = torch.arange(32768, dtype=torch.int32).clamp_max(0x7F7F).short().view(torch.bfloat16).reshape(8, 4096)
    x = torch.zeros(8, 32, 4096, dtype=torch.bfloat16)
    x[:, 0] = peak
    x[:, 1] = -peak
    yield "peaks", x.reshape(256, 4096)
    yield "wide", (torch.randn(256, 3584) * torch.exp2(torch.randint(-100, 101, (256, 3584)).float())).bfloat16()


def compare(run, name, x):
    hidden = x.size(1)
    src = x.contiguous().npu()
    reference = torch.full((hidden // 64, 128 * 132), 85, dtype=torch.uint8, device="npu")
    actual = torch.full_like(reference, 170)
    trace = torch.zeros((24, 4, 4), dtype=torch.int64, device="npu")
    rc = run(
        torch.npu.current_stream().npu_stream,
        src.data_ptr(),
        reference.data_ptr(),
        actual.data_ptr(),
        trace.data_ptr(),
        hidden,
    )
    if rc:
        raise RuntimeError(f"bf16_tokens_probe returned {rc}")

    # Correctness-only readback. The two variants have distinct output guards.
    events = [e for e in decode(trace.cpu()) if e.stage != "Kernel"]
    assert [(e.core, e.y, e.panel_simd) for e in events] == [(s, s, flag) for s in range(8) for flag in (False, True)]
    assert all(e.stage == "PackXTokens" and e.slot == -1 and e.lane == "AIV1" and not e.issue for e in events)
    a, b = reference.cpu(), actual.cpu()
    diff = a != b
    data = int(diff[:, : 128 * 128].sum())
    scales = int(diff[:, 128 * 128 :].sum())
    print(f"{name} H={hidden} MX={data} SF={scales}")
    for tile, offset in diff.nonzero()[:4].tolist():
        print(f"  {tile=} {offset=} simt={int(a[tile, offset])} simd={int(b[tile, offset])}")
    return data + scales


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.manual_seed(47)
    run = ct.CDLL(str(args.library.resolve())).bf16_tokens_probe
    run.argtypes = [ct.c_void_p] + [ct.c_uint64] * 4 + [ct.c_uint32]
    if sum(compare(run, name, x) for name, x in cases()):
        raise SystemExit("Shared BF16 token quantization differs from SIMT")


if __name__ == "__main__":
    main()
