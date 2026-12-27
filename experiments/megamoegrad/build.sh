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
bisheng -DMEGAMOEGRAD_L1_SLOTS="$slots" -DMEGAMOEGRAD_DX_STRIDE="$stride" -DMEGAMOEGRAD_HOME_ACK="$ack" \
  -DMEGAMOEGRAD_DW_QUEUE="$queue" \
  -x asc --npu-arch=dav-3510 -std=c++17 -O3 -fPIC -shared -Icsrc \
  -I"$ASCEND_HOME_PATH/include" csrc/backward.asc -L"$ASCEND_HOME_PATH/lib64" \
  -lascendcl -lruntime -o "${1:-libmegamoegrad.so}"
