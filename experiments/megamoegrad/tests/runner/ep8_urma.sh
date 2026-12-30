#!/usr/bin/env bash
# From an isolated worktree with CANN and the matching DeepEP/SHMEM environment active.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
repo=$(cd "$root/../.." && pwd)
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
out=$(realpath -m "${1:?supply an unused run directory}")
mkdir -p "$(dirname "$out")"
mkdir "$out"
cd "$root"
export TASK_QUEUE_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export ASCEND_RT_VISIBLE_DEVICES=${MEGAMOEGRAD_CARDS:-0,1,2,3,4,5,6,7}
IFS=, read -ra cards <<< "$ASCEND_RT_VISIBLE_DEVICES"
world=${#cards[@]}
[[ $world == 2 || $world == 8 ]] || exit 1
[[ $(printf '%s\n' "${cards[@]}" | sort -u | wc -l) == "$world" ]] || exit 1
echo "$ASCEND_RT_VISIBLE_DEVICES" > "$out/devices.txt"
export DEEPEP_SHMEM_ENDPOINT=${DEEPEP_SHMEM_ENDPOINT:-tcp://127.0.0.1:28712}
export MEGAMOEGRAD_URMA=1 MEGAMOEGRAD_EXPERT_PULL=1 MEGAMOEGRAD_DATA_FLAG=2
export MEGAMOEGRAD_QPS=${MEGAMOEGRAD_QPS:-28} MEGAMOEGRAD_ADMIT=1 MEGAMOEGRAD_DIRECT=1 MEGAMOEGRAD_OVERLAP=1
export MEGAMOEGRAD_DW_CREDITS=${MEGAMOEGRAD_DW_CREDITS:-4}
export MEGAMOEGRAD_WIDE_DW=${MEGAMOEGRAD_WIDE_DW:-0}
export MEGAMOEGRAD_DGRAD_CORES=${MEGAMOEGRAD_DGRAD_CORES:-0}
git -C "$repo" rev-parse HEAD > "$out/revision"
git -C "$SHMEM_HOME" rev-parse HEAD >> "$out/revision"
env | grep -E '^MEGAMOEGRAD_[A-Z0-9_]+=[0-9]+$' | sort > "$out/build.env"
cp -r csrc build.sh "$out/"
bash build.sh >"$out/build.log" 2>&1
sha256sum libmegamoegrad.so > "$out/kernel.sha256"
args=(python -m torch.distributed.run --standalone --nproc-per-node="$world" tests/run_megamoegrad.py
    --case small --ep "$world" --seq 4096 --hidden 3584 --ffn 1792 --expert-per-rank 8 --topk 8
    --seed 20260825 --flexbal --routing-mode balanced --shared-expert fused --shared-weight mx
    --save-shared-gate-up --timeout 1800)
stage() {
    local name=$1
    shift
    npu-smi info >"$out/$name.devices"
    for card in "${cards[@]}"; do
        if [[ ! $card =~ ^[0-9]+$ ]] || ! grep -Eq "No running processes found in NPU[[:space:]]+$card([^0-9]|$)" "$out/$name.devices"; then
            echo "Cannot confirm idle NPU $card, see $out/$name.devices" >&2
            return 1
        fi
    done
    sha256sum -c "$out/kernel.sha256"
    "${args[@]}" "$@" > "$out/$name.log" 2>&1
}
stage precision --output "$out/precision.json"
stage perf --perf --profile-dir "$out/profiles" --output "$out/perf.json"
stage timer --timer-dir "$out/stamps"
python tests/runner/analyze_ep8.py "$out" | tee "$out/analysis.log"
python tests/runner/pipeline_ep8.py "$out" | tee "$out/pipeline.log"
python tests/runner/windows_ep8.py "$out" | tee "$out/windows.log"
mkdir "$out/trace"
python -m experiments.megamoegrad.tests.runner.check_data_flag "$out/precision.json" \
    "$out/stamps" "$out/trace" --direct --credits "$MEGAMOEGRAD_DW_CREDITS" > "$out/audit.log"
echo "Checked $world ranks x 30 steps in $out"
