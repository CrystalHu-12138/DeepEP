"""Read-only frequency sampler for a list of physical 950DT cards in rank order.
Run from a separate shell. No device context, ACL calls or stream synchronization.
"""
from pathlib import Path
import csv
import ctypes as ct
import sys
import time


def sample(root, cards):
    lib = ct.CDLL("libdrvdsmi_host.so")
    api = lib.dsmi_get_aicore_info
    # dsmi_common_interface.h: struct dsmi_aicore_info_stru { unsigned freq, curfreq; }
    info = (ct.c_uint * 2)()
    api.argtypes = (ct.c_int, ct.POINTER(ct.c_uint))
    until = time.monotonic() + 200
    with (root / "clocks.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(("start_ns", "end_ns", "card", "aic_mhz", "nominal_mhz", "rank"))
        while not (root / "perf.json").exists() and time.monotonic() < until:
            begin = time.monotonic()
            for rank, card in enumerate(cards):
                start = time.time_ns()
                rc = api(card, info)
                end = time.time_ns()
                if rc:
                    raise RuntimeError(f"DSMI error on card {card}, code {rc}")
                w.writerow((start, end, card, info[1], info[0], rank))
            time.sleep(max(0.002, 0.005-(time.monotonic()-begin)))


if __name__ == "__main__":
    cards = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(8))
    if len(set(cards)) != len(cards) or any(card < 0 for card in cards):
        raise ValueError("Expected distinct nonnegative physical card IDs")
    sample(Path(sys.argv[1]), cards)
