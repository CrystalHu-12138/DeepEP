"""950 DT correctness only. Check both AIV lanes and every byte of the A12 pair."""

import argparse
import ctypes as ct
from pathlib import Path
import sys

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from timer import decode  # noqa: E402


def cases(workers):
    for rows, h in ((4096, 3584), (workers, 512), (2 * workers + 1, 768), (workers + 1, 6656)):
        yield "random", torch.randn(rows, h).bfloat16(), (torch.randn(rows, h) * 7).bfloat16(), True
    ties = torch.tensor([448, 1.0625, 1.1875, 2**-10, 3 * 2**-10, 0, 2**-126, 0.0146484375])
    x = torch.stack((ties, -ties), dim=1).flatten().repeat(3 * workers + 1, 16)
    x[:, ::128] = 450
    x[::7] = -0.0
    yield "ties", x.bfloat16(), (-x.flip(1)).bfloat16(), True
    peaks = torch.arange(32768, dtype=torch.int32).clamp_max(0x7F7F).short().view(torch.bfloat16)
    x = torch.zeros(32768, 32, dtype=torch.bfloat16)
    x[:, 0] = peaks
    x[:, 1] = -peaks
    yield "peaks", x.reshape(1024, 1024), x.flip(0).reshape(1024, 1024), True
    for rows, h in ((workers - 1, 3584), (workers, 6912)):
        yield "fallback", torch.randn(rows, h).bfloat16(), torch.randn(rows, h).bfloat16(), False


def compare(run, cores, name, x, dy, fast):
    rows, h = x.shape
    record = h + h // 32
    pitch = (2 * record + 31) & ~31
    a, b = x.contiguous().npu(), dy.contiguous().npu()
    ref = torch.full((rows + 2, pitch), 85, dtype=torch.uint8, device="npu")
    out = torch.full_like(ref, 170)
    raw = torch.zeros((3 * cores, 4, 4), dtype=torch.int64, device="npu")
    rc = run(
        torch.npu.current_stream().npu_stream,
        a.data_ptr(),
        b.data_ptr(),
        ref.data_ptr() + pitch,
        out.data_ptr() + pitch,
        raw.data_ptr(),
        rows,
        h,
        cores,
    )
    if rc:
        raise RuntimeError(f"make_pair_probe returned {rc}")
    events = [e for e in decode(raw.cpu()) if e.stage != "Kernel"]
    workers = 2 * cores
    assert [(e.x, e.panel_simd) for e in events] == [(w, path) for w in range(workers) for path in (False, fast)]
    for e in events:
        assert e.stage == "MakePair" and not e.issue and e.slot == -2 and e.y == workers
        assert (e.core, e.lane) == (e.x // 2, f"AIV{e.x % 2}")
    ref, out = ref.cpu(), out.cpu()
    assert (ref[[0, -1]] == 85).all() and (out[[0, -1]] == 170).all()
    ref, out = ref[1:-1], out[1:-1]
    diff = ref != out
    data = int(diff[:, :h].sum() + diff[:, record : record + h].sum())
    scales = int(diff[:, h:record].sum() + diff[:, record + h : 2 * record].sum())
    pad = int(((ref[:, 2 * record :] != 0) | (out[:, 2 * record :] != 0)).sum())
    print(f"{name} {rows}x{h} {'SIMD' if fast else 'SIMT'} MX={data} SF={scales} PAD={pad}")
    if data or scales or pad:
        first = int(diff.any(dim=1).int().argmax())
        for col in diff[first].nonzero().flatten()[:5].tolist():
            print(f"  row={first} col={col} simt={int(ref[first, col])} actual={int(out[first, col])}")
    return data + scales + pad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cores", type=int, default=32)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.manual_seed(47)
    run = ct.CDLL(str(args.library.resolve())).make_pair_probe
    run.argtypes = [ct.c_void_p] + [ct.c_uint64] * 5 + [ct.c_uint32] * 3
    if sum(compare(run, args.cores, *case) for case in cases(2 * args.cores)):
        raise SystemExit("MakePair differs from SIMT")


if __name__ == "__main__":
    main()
