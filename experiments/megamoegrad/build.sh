#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source CANN set_env.sh first}"
slots=${MEGAMOEGRAD_L1_SLOTS:-4}
[[ $slots =~ ^[2-6]$ ]] || { echo "MEGAMOEGRAD_L1_SLOTS must be 2..6" >&2; exit 1; }
stride=${MEGAMOEGRAD_DX_STRIDE:-1}
[[ $stride =~ ^[01]$ ]] || { echo "MEGAMOEGRAD_DX_STRIDE must be 0 or 1" >&2; exit 1; }
ack=${MEGAMOEGRAD_HOME_ACK:-1}
[[ $ack =~ ^[01]$ ]] || { echo "MEGAMOEGRAD_HOME_ACK must be 0 or 1" >&2; exit 1; }
queue=${MEGAMOEGRAD_DW_QUEUE:-1}
[[ $queue =~ ^[01]$ ]] || { echo "MEGAMOEGRAD_DW_QUEUE must be 0 or 1" >&2; exit 1; }
pull=${MEGAMOEGRAD_EXPERT_PULL:-0}
[[ $pull =~ ^[01]$ ]] || { echo "MEGAMOEGRAD_EXPERT_PULL must be 0 or 1" >&2; exit 1; }
if [[ $pull == 1 && ${MEGAMOEGRAD_URMA:-0} != 1 ]]; then
  echo "MEGAMOEGRAD_EXPERT_PULL requires MEGAMOEGRAD_URMA=1" >&2
  exit 1
fi
flag=${MEGAMOEGRAD_DATA_FLAG:-0}
direct=${MEGAMOEGRAD_DIRECT:-0}
overlap=${MEGAMOEGRAD_OVERLAP:-0}
wave=${MEGAMOEGRAD_WAVE:-2}
split_mx=${MEGAMOEGRAD_SPLIT_MX:-0}
stream_z=${MEGAMOEGRAD_STREAM_Z:-0}
[[ $stream_z =~ ^[01]$ ]] || exit 1
[[ $split_mx =~ ^[012]$ ]] || exit 1
if [[ ! $wave =~ ^(1|2|4|8|16)$ || ( $wave != 2 && $overlap != 1 ) ]]; then
  echo "WAVE must be 1, 2, 4, 8 or 16. Non-default widths require OVERLAP" >&2
  exit 1
fi
early=${MEGAMOEGRAD_EARLY_DW:-0}
gather=${MEGAMOEGRAD_GATHER:-0}
pair_cache=${MEGAMOEGRAD_PAIR_CACHE:-0}
if [[ ! $pair_cache =~ ^[0123]$ || ( $pair_cache != 0 && ( $gather != 1 || $flag != 2 ||
       $pull != 1 || ${MEGAMOEGRAD_ADMIT:-1} != 1 || $direct != 1 ) ) ]]; then
  echo "PAIR_CACHE requires GATHER, DATA_FLAG=2, EXPERT_PULL, ADMIT and DIRECT" >&2
  exit 1
fi
fix_pair=${MEGAMOEGRAD_FIX_PAIR:-0}
dgrad_fix=${MEGAMOEGRAD_DGRAD_FIX:-0}
if [[ ! $dgrad_fix =~ ^[035]$ || ( $dgrad_fix != 0 && $fix_pair != 1 ) ]]; then
  echo "DGRAD_FIX selects 3 or 5 with FIX_PAIR=1" >&2
  exit 1
fi
fix_only=${MEGAMOEGRAD_FIX_ONLY:-0}
if [[ ! $fix_only =~ ^[01]$ || ( $fix_only == 1 && ( $flag != 2 || $fix_pair != 0 ||
       ${MEGAMOEGRAD_QPS:-32} != 28 ) ) ]]; then
  echo "FIX_ONLY requires DATA_FLAG=2, QPS=28 and FIX_PAIR=0" >&2
  exit 1
fi
pair_dx=${MEGAMOEGRAD_PAIR_DX:-0}
credits=${MEGAMOEGRAD_DW_CREDITS:-4}
lead=${MEGAMOEGRAD_C3_LEAD:-0}
guard=${MEGAMOEGRAD_C5_GUARD:-0}
[[ $guard =~ ^[01]$ && ( $guard == 0 || $lead == 2 ) ]] || exit 1
rotate=${MEGAMOEGRAD_ROTATE_PACK:-0}
dx_cores=${MEGAMOEGRAD_DGRAD_CORES:-0}
wide_dw=${MEGAMOEGRAD_WIDE_DW:-0}
shared_team=${MEGAMOEGRAD_SHARED_TEAM:-0}
if [[ ! $shared_team =~ ^[01]$ || ( $shared_team == 1 && ( $dx_cores == 0 || $wide_dw != 2 ) ) ]]; then
  echo "SHARED_TEAM requires DGRAD_CORES and WIDE_DW=2" >&2
  exit 1
fi
row_dw=${MEGAMOEGRAD_ROW_DW:-0}
pair_k=${MEGAMOEGRAD_PAIR_K:-0}
ring=${MEGAMOEGRAD_UNROLL_RING:-0}
sweep=${MEGAMOEGRAD_DW_SWEEP:-0}
dw_triple=${MEGAMOEGRAD_DW_TRIPLE:-0}
if [[ ! $dw_triple =~ ^[01]$ || ( $dw_triple == 1 && $flag != 2 ) ]]; then
  echo "DW_TRIPLE requires DATA_FLAG=2" >&2
  exit 1
fi
if [[ ! $sweep =~ ^[01]$ || ( $sweep == 1 && $flag != 2 ) ]]; then
  echo "DW_SWEEP requires DATA_FLAG=2" >&2
  exit 1
fi
if [[ ! $ring =~ ^[01]$ || ( $ring == 1 && ( $flag != 2 || $slots != 4 ) ) ]]; then
  echo "UNROLL_RING requires DATA_FLAG=2 and four L1 slots" >&2
  exit 1
fi
mixed=${MEGAMOEGRAD_MIX_QP:-0}
grad_phase=${MEGAMOEGRAD_GRAD_PHASE:-0}
if [[ ! $grad_phase =~ ^[0-3]$ || ( $grad_phase != 0 && ( $flag != 2 || ${MEGAMOEGRAD_QPS:-32} != 32 ) ) ]]; then
  echo "GRAD_PHASE needs DATA_FLAG=2, QPS=32 and a phase in 0..3" >&2
  exit 1
fi
gate_dma=${MEGAMOEGRAD_GATE_DMA:-0}
[[ $gate_dma =~ ^[01]$ ]] || exit 1
clear_tiles=${MEGAMOEGRAD_CLEAR_TILES:-0}
pair_bind=${MEGAMOEGRAD_PAIR_BIND:-0}
if [[ ! $pair_bind =~ ^[01]$ || ( $pair_bind == 1 && $flag != 2 ) ]]; then
  echo "PAIR_BIND requires DATA_FLAG=2" >&2
  exit 1
fi
if [[ ! $clear_tiles =~ ^[01]$ || ( $clear_tiles == 1 && $flag != 2 ) ]]; then
  echo "CLEAR_TILES requires DATA_FLAG=2" >&2
  exit 1
fi
dx_prefetch=${MEGAMOEGRAD_DX_PREFETCH:-0}
if [[ ! $dx_prefetch =~ ^[01]$ || ( $dx_prefetch == 1 && ( $mixed != 1 || $flag != 2 ) ) ]]; then
  echo "DX_PREFETCH needs MIX_QP and DATA_FLAG=2" >&2
  exit 1
fi
reuse_routes=${MEGAMOEGRAD_REUSE_ROUTES:-0}
if [[ ! $reuse_routes =~ ^[01]$ || ( $reuse_routes == 1 && $mixed != 1 ) ]]; then
  echo "REUSE_ROUTES needs MIX_QP" >&2
  exit 1
fi
private_rows=${MEGAMOEGRAD_PRIVATE_ROWS:-0}
defer_dp=${MEGAMOEGRAD_DEFER_DP:-0}
if [[ ! $defer_dp =~ ^[01]$ || ( $defer_dp == 1 && $private_rows != 1 ) ]]; then
  echo "DEFER_DP requires PRIVATE_ROWS" >&2
  exit 1
fi
if [[ ! $private_rows =~ ^[01]$ || ( $private_rows == 1 && ( $pull != 1 || $flag != 2 ||
       $pair_dx == 1 || ( ${MEGAMOEGRAD_QPS:-32} != 28 && $mixed != 1 ) ) ) ]]; then
  echo "PRIVATE_ROWS needs pull with DATA_FLAG=2, QPS=28 or MIX_QP, and single-bank dX" >&2
  exit 1
fi
if [[ ! $mixed =~ ^[01]$ || ( $mixed == 1 && ( $direct != 1 || ${MEGAMOEGRAD_URMA_DX_BATCH:-1} != 1 ||
       $pair_dx == 1 ) ) ]]; then
  echo "MIX_QP needs DIRECT, DX_BATCH and single-bank dX" >&2
  exit 1
fi
if [[ ! $pair_k =~ ^[01]$ || ( $pair_k == 1 && ( $flag != 2 || $slots == [35] ) ) ]]; then
  echo "PAIR_K requires DATA_FLAG=2 and an even L1 slot count" >&2
  exit 1
fi
if [[ ! $row_dw =~ ^[01]$ || ( $row_dw == 1 && $wide_dw == 0 ) ]]; then
  echo "ROW_DW requires WIDE_DW" >&2
  exit 1
fi
if [[ ! $wide_dw =~ ^[012]$ || ( $wide_dw != 0 && ( $flag != 2 || $fix_pair == 1 || ! ${MEGAMOEGRAD_QPS:-32} =~ ^(28|32)$ ) ) ]]; then
  echo "WIDE_DW requires DATA_FLAG=2, QPS=28 or 32 and FIX_PAIR=0 or 2" >&2
  exit 1
fi
if [[ ! $dx_cores =~ ^(0|10|11|12|13|14|15|16)$ ||
      ( $dx_cores != 0 && ( $flag != 2 || ${MEGAMOEGRAD_QPS:-32} != 28 ) ) ]]; then
  echo "DGRAD_CORES requires 10..16 cores, DATA_FLAG=2 and QPS=28" >&2
  exit 1
fi
if [[ ! $rotate =~ ^[01]$ || ( $rotate == 1 && $overlap != 1 ) ]]; then
  echo "ROTATE_PACK requires OVERLAP=1" >&2
  exit 1
fi
if [[ ! $lead =~ ^[0124]$ || ( $lead != 0 && $flag != 2 ) ]]; then
  echo "C3_LEAD needs DATA_FLAG=2 and a lookahead of 1, 2 or 4" >&2
  exit 1
fi
if [[ $credits != 4 && ( $credits != 8 || $direct != 1 ) ]]; then
  echo "DW_CREDITS must be 4, or 8 with DIRECT" >&2
  exit 1
fi
[[ $pair_dx =~ ^[01]$ ]] || exit 1
if [[ $pair_dx == 1 && $flag != 2 ]]; then
  echo "PAIR_DX requires DATA_FLAG=2" >&2
  exit 1
fi
[[ $fix_pair =~ ^[012]$ ]] || exit 1
if [[ $fix_pair != 0 && $flag != 2 ]]; then
  echo "FIX_PAIR requires DATA_FLAG=2" >&2
  exit 1
fi
[[ $gather =~ ^[01]$ ]] || exit 1
if [[ $gather == 1 && $flag != 2 ]]; then
  echo "GATHER requires DATA_FLAG=2" >&2
  exit 1
fi
[[ $early =~ ^[01]$ ]] || exit 1
if [[ $early == 1 && ( $overlap != 1 || $direct != 1 ) ]]; then
  echo "EARLY_DW needs OVERLAP and DIRECT" >&2
  exit 1
fi
[[ $overlap =~ ^[01]$ ]] || { echo "MEGAMOEGRAD_OVERLAP must be 0 or 1" >&2; exit 1; }
if [[ $overlap == 1 && $flag != 2 ]]; then
  echo "MEGAMOEGRAD_OVERLAP requires DATA_FLAG=2" >&2
  exit 1
fi
[[ $direct =~ ^[01]$ ]] || { echo "MEGAMOEGRAD_DIRECT must be 0 or 1" >&2; exit 1; }
if [[ $direct == 1 && $flag != 2 ]]; then
  echo "MEGAMOEGRAD_DIRECT requires DATA_FLAG=2" >&2
  exit 1
fi
[[ $flag =~ ^[012]$ ]] || exit 1
if [[ $flag != 0 && ( $pull != 1 || ${MEGAMOEGRAD_ADMIT:-1} != 1 ) ]]; then
  echo "Data flag requires EXPERT_PULL and ADMIT" >&2
  exit 1
fi
extra=()
if [[ ${MEGAMOEGRAD_URMA:-0} == 1 ]]; then
  s=${SHMEM_HOME:?set SHMEM_HOME to the runtime-matched SHMEM source root}
  test -f "$s/include/shmem.h"
  prep=${MEGAMOEGRAD_PREP_DX:-1}
  if [[ $pull == 1 ]]; then prep=0; fi
  [[ $prep =~ ^[01]$ ]] || { echo "MEGAMOEGRAD_PREP_DX must be 0 or 1" >&2; exit 1; }
  admit=${MEGAMOEGRAD_ADMIT:-1}
  [[ $admit =~ ^[01]$ ]] || { echo "MEGAMOEGRAD_ADMIT must be 0 or 1" >&2; exit 1; }
  batch=${MEGAMOEGRAD_URMA_DX_BATCH:-1}
  qps=${MEGAMOEGRAD_QPS:-32}
  [[ $qps =~ ^(28|32)$ ]] || { echo "MEGAMOEGRAD_QPS must be 28 or 32" >&2; exit 1; }
  if [[ $qps == 28 && $flag != 2 ]]; then
    echo "28 groups require MEGAMOEGRAD_DATA_FLAG=2" >&2
    exit 1
  fi
  [[ $batch =~ ^[01]$ ]] || { echo "MEGAMOEGRAD_URMA_DX_BATCH must be 0 or 1" >&2; exit 1; }
  extra=(-DMEGAMOEGRAD_URMA=1 -DMEGAMOEGRAD_QPS="$qps" -DMEGAMOEGRAD_URMA_DX_BATCH="$batch" -DMEGAMOEGRAD_ADMIT="$admit" -DMEGAMOEGRAD_PREP_DX="$prep" -I"$s/include" -I"$s/src" -I"$s/src/device" -I"$s/src/device_simt"
         -I"$ASCEND_HOME_PATH/pkg_inc" -I"$ASCEND_HOME_PATH/pkg_inc/runtime"
         -I"$ASCEND_HOME_PATH/compiler/tikcpp/tikcfw" -I"$ASCEND_HOME_PATH/compiler/tikcpp/tikcfw/interface"
         -I"$ASCEND_HOME_PATH/compiler/tikcpp/tikcfw/impl")
fi
bisheng "${extra[@]}" -DMEGAMOEGRAD_L1_SLOTS="$slots" -DMEGAMOEGRAD_DX_STRIDE="$stride" -DMEGAMOEGRAD_HOME_ACK="$ack" \
  -DMEGAMOEGRAD_DIRECT="$direct" -DMEGAMOEGRAD_OVERLAP="$overlap" \
  -DMEGAMOEGRAD_PAIR_DX="$pair_dx" \
  -DMEGAMOEGRAD_PAIR_CACHE="$pair_cache" \
  -DMEGAMOEGRAD_WAVE="$wave" \
  -DMEGAMOEGRAD_REUSE_ROUTES="$reuse_routes" -DMEGAMOEGRAD_DX_PREFETCH="$dx_prefetch" \
  -DMEGAMOEGRAD_SPLIT_MX="$split_mx" -DMEGAMOEGRAD_CLEAR_TILES="$clear_tiles" -DMEGAMOEGRAD_PAIR_BIND="$pair_bind" \
  -DMEGAMOEGRAD_DW_CREDITS="$credits" \
  -DMEGAMOEGRAD_C3_LEAD="$lead" \
  -DMEGAMOEGRAD_C5_GUARD="$guard" \
  -DMEGAMOEGRAD_STREAM_Z="$stream_z" \
  -DMEGAMOEGRAD_ROTATE_PACK="$rotate" \
  -DMEGAMOEGRAD_DGRAD_CORES="$dx_cores" \
  -DMEGAMOEGRAD_WIDE_DW="$wide_dw" \
  -DMEGAMOEGRAD_SHARED_TEAM="$shared_team" \
  -DMEGAMOEGRAD_ROW_DW="$row_dw" \
  -DMEGAMOEGRAD_PAIR_K="$pair_k" \
  -DMEGAMOEGRAD_UNROLL_RING="$ring" \
  -DMEGAMOEGRAD_DW_SWEEP="$sweep" -DMEGAMOEGRAD_DW_TRIPLE="$dw_triple" -DMEGAMOEGRAD_GATE_DMA="$gate_dma" \
  -DMEGAMOEGRAD_MIX_QP="$mixed" \
  -DMEGAMOEGRAD_PRIVATE_ROWS="$private_rows" -DMEGAMOEGRAD_DEFER_DP="$defer_dp" \
  -DMEGAMOEGRAD_FIX_ONLY="$fix_only" \
  -DMEGAMOEGRAD_EARLY_DW="$early" -DMEGAMOEGRAD_GATHER="$gather" -DMEGAMOEGRAD_FIX_PAIR="$fix_pair" \
  -DMEGAMOEGRAD_DGRAD_FIX="$dgrad_fix" -DMEGAMOEGRAD_GRAD_PHASE="$grad_phase" \
  -DMEGAMOEGRAD_DW_QUEUE="$queue" -DMEGAMOEGRAD_EXPERT_PULL="$pull" -DMEGAMOEGRAD_DATA_FLAG="$flag" \
  -x asc --npu-arch=dav-3510 -std=c++17 -O3 -fPIC -shared -Icsrc \
  -I"$ASCEND_HOME_PATH/include" csrc/backward.asc -L"$ASCEND_HOME_PATH/lib64" \
  -lascendcl -lruntime -o "${1:-libmegamoegrad.so}"
