#!/usr/bin/env bash
# Run one stage at a time with two idle devices already selected.
set -euo pipefail
: "${ASCEND_RT_VISIBLE_DEVICES:?select two idle NPUs}"
[[ $ASCEND_RT_VISIBLE_DEVICES =~ ^([0-9]+),([0-9]+)$ && ${BASH_REMATCH[1]} != "${BASH_REMATCH[2]}" ]] || exit 2
out=${2:?provide an output directory}
mkdir -p "$out"
export TASK_QUEUE_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
case "$1" in
  precision) args=(--output "$out/precision.json") ;;
  perf) test -s "$out/precision.json"
        args=(--perf --profile-dir "$out/profiles" --output "$out/perf.json") ;;
  timer) test -s "$out/perf.json"
         args=(--timer-dir "$out/stamps") ;;
  *) echo "expected precision, perf or timer" >&2; exit 2 ;;
esac
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  "$(dirname "$0")/../run_megamoegrad.py" --case small --ep 2 --seq 4096 \
  --hidden 3584 --ffn 1792 --expert-per-rank 8 --topk 8 --seed 20260825 \
  --flexbal --routing-mode balanced --shared-expert fused --shared-weight mx \
  --save-shared-gate-up --timeout 1800 "${args[@]}"
