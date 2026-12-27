# Paired local dX reads

This is an independent candidate on ownerpack 3c3e2c6. Only the streaming
dX sender changes. C5 still writes a retained contiguous FP32 panel. The
Matmul token tile stays at 256. Each physical writer keeps rows
`core + k * workers` in their original order and computes the destination
from each original inverse route. For widths up to 4096 supported by the
existing full-panel path, read two rows at a start-to-start stride of
`workers * hidden * 4`, then run the original RNE vector conversion on the
contiguous pair. Send each result separately. An odd final row uses one read.
Widths above 4096 retain the single-row path when eligible. Shared, partial
and unsupported panels retain the existing cast and transfer paths.

UB slots remain [16,64) and [64,112) KiB, each holding 8192 FP32 inputs and
8192 BF16 outputs. MTE2 signals V after the complete read. MTE3 waits for V,
then signals the reusable slot after the last row PUT. Both slots drain before
flush and the existing sent mask. AIV0 releases live dW credits before it takes
a dX stripe. AIV1 uses only its own UB. The four DxReady checks, dP readiness,
claim and completion masks, early home gates and timeout are unchanged.
Joint stripes store one FP32 dP word per route. Independent dP still uses A5.

## Local build

From `experiments/megamoegrad` after sourcing CANN, the default build enables
paired reads. The environment switch rebuilds the single-row control.

```bash
MEGAMOEGRAD_HOME_ACK=0 bash build.sh /tmp/dxstride.so
MEGAMOEGRAD_HOME_ACK=0 MEGAMOEGRAD_DX_STRIDE=0 bash build.sh /tmp/dxsingle.so
python3 -B tests/test_dx_stream.py
python3 -B tests/test_dw_group.py
python3 -B tests/test_timer.py
```

## Device correctness diagnostic

On an idle 950 DT device, build once and run the separate local-only probe.
It calls both production transfer loops with two disjoint simulated peer
destinations per lane. Each AIV uses its own output buffers. Both single-row and
paired arms are checked against an independent CPU bitwise map for dX and dP,
including the unused half of each row, 32-byte dP padding and outer guards.
Six cases cover odd tails, maximum paired width, joint and dX-only paths.
The dX-only probe expects all dP lines to remain untouched. The separate A5
sender is checked by the real queue test and the distributed audit.

```bash
bisheng -x asc --npu-arch=dav-3510 -std=c++17 -O3 -fPIC -shared -Icsrc -I"$ASCEND_HOME_PATH/include" tests/dx_stride_probe.asc -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -o /tmp/dx_stride_probe.so
python3 tests/check_dx_stride.py /tmp/dx_stride_probe.so --device 0
```

Each arm runs twice. The first pass includes an explicit MTE3 wait to observe
`First` and records the rest through both slot releases as `Rest`. The second
pass records `Whole` without the intermediate fence. The probe includes no
fabric traffic. Its host reads and diagnostic fences belong outside performance
collection. The production template removes the first-write observation at
compile time, including for timed runs.

## Distributed validation

Run overwrite, accumulation, bitwise repeatability and general fallback cases.
Use the standard continuous 30-launch measurement, keeping all trace exports
and precision checks outside that interval. Use uninstrumented kernel_details
on launches 6 through 30 for the formal same-round slowest-rank comparison.

From a completed EP8 run root containing `src`, `precision` and `timer`, run

```bash
python3 src/experiments/megamoegrad/tests/runner/check_ownerpack.py --dx-stride > dx_stride.json
```

Omit the flag for the original single-row build. The audit checks every dW
group, all C5 column issues, four readiness shards, each physical dX writer,
joint or independent dP, home release, and SyncReturns. It reconstructs the
expected command plan from the trace. The balanced EP8 fixture has 32,768
separate dX writes and 32,768 dP words per rank, with 16,384 paired local reads.
The per-lane totals include the final AIV's service and delays from the C5 issue
and from the last required completion mark. C5 issue alone cannot certify FIX
retirement. Timed PutDx spans the full transfer through flush on both lanes.
Bit 27 of PutDx.x marks a paired read and requires the existing stream bit.
Joint dP is counted once in physical time. Legacy traces remain decodable.
