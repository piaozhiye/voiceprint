#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
CC=${AARCH64_CC:-aarch64-buildroot-linux-gnu-gcc}
OUT=${XR_CAPTURE_OUT:-$ROOT/board/xz_capture}

command -v "$CC" >/dev/null 2>&1 || {
    echo "找不到交叉编译器: $CC；请设置 AARCH64_CC" >&2
    exit 2
}
"$CC" -O2 -Wall -Wextra -o "$OUT" "$ROOT/board/xr_capture.c" -ldl -lm
file "$OUT"
echo "构建完成: $OUT"
