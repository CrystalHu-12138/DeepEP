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
  [[ $batch =~ ^[01]$ ]] || { echo "MEGAMOEGRAD_URMA_DX_BATCH must be 0 or 1" >&2; exit 1; }
  extra=(-DMEGAMOEGRAD_URMA=1 -DMEGAMOEGRAD_URMA_DX_BATCH="$batch" -DMEGAMOEGRAD_ADMIT="$admit" -DMEGAMOEGRAD_PREP_DX="$prep" -I"$s/include" -I"$s/src" -I"$s/src/device" -I"$s/src/device_simt"
         -I"$ASCEND_HOME_PATH/pkg_inc" -I"$ASCEND_HOME_PATH/pkg_inc/runtime"
         -I"$ASCEND_HOME_PATH/compiler/tikcpp/tikcfw" -I"$ASCEND_HOME_PATH/compiler/tikcpp/tikcfw/interface"
         -I"$ASCEND_HOME_PATH/compiler/tikcpp/tikcfw/impl")
fi
bisheng "${extra[@]}" -DMEGAMOEGRAD_L1_SLOTS="$slots" -DMEGAMOEGRAD_DX_STRIDE="$stride" -DMEGAMOEGRAD_HOME_ACK="$ack" \
  -DMEGAMOEGRAD_DW_QUEUE="$queue" -DMEGAMOEGRAD_EXPERT_PULL="$pull" -DMEGAMOEGRAD_DATA_FLAG="$flag" \
  -x asc --npu-arch=dav-3510 -std=c++17 -O3 -fPIC -shared -Icsrc \
  -I"$ASCEND_HOME_PATH/include" csrc/backward.asc -L"$ASCEND_HOME_PATH/lib64" \
  -lascendcl -lruntime -o "${1:-libmegamoegrad.so}"
