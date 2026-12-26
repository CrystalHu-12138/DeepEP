#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source CANN set_env.sh first}"
bisheng -x asc --npu-arch=dav-3510 -std=c++17 -O3 -fPIC -shared -Icsrc \
  -I"$ASCEND_HOME_PATH/include" csrc/backward.asc -L"$ASCEND_HOME_PATH/lib64" \
  -lascendcl -lruntime -o "${1:-libmegamoegrad.so}"
