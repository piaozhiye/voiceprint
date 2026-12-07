#!/bin/sh
# Capture one utterance with the project's ALSA/VAD recorder, then enroll or
# identify it with the open-source sherpa-onnx CAMPPlus model.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
CAPTURE=${XR_CAPTURE_BIN:-$ROOT/board/xz_capture}
PYTHON=${PYTHON:-python3}
MODEL=${XR_VOICEPRINT_MODEL:-$ROOT/models/campplus.onnx}
DB=${XR_VOICEPRINT_DB:-${HOME:-/tmp}/.local/share/voiceprint-demo}
DEVICE=${XR_MIC:-hw:CARD=rockchipes8388,DEV=0}
OUT=${XR_VOICEPRINT_WAV:-/tmp/xiaorui-voiceprint.wav}

usage() {
    echo "用法: $0 enroll <姓名> [--replace] | identify [阈值]" >&2
    echo "可设置 XR_MIC、XR_VOICEPRINT_MODEL、XR_VOICEPRINT_DB、XR_CAPTURE_BIN、PYTHON" >&2
    exit 2
}

[ "$#" -ge 1 ] || usage
command=$1
shift
case "$command" in
    enroll)
        [ "$#" -ge 1 ] || usage
        name=$1
        shift
        replace=0
        if [ "${1:-}" = "--replace" ]; then replace=1; shift; fi
        [ "$#" -eq 0 ] || usage
        ;;
    identify)
        threshold=${1:-0.62}
        [ "$#" -le 1 ] || usage
        ;;
    *) usage ;;
esac

[ -x "$CAPTURE" ] || { echo "找不到可执行 ALSA 采集程序: $CAPTURE" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "找不到 CAMPPlus 模型: $MODEL" >&2; exit 2; }

echo "ALSA 设备: $DEVICE（16 kHz / mono / S16_LE），请说一段自然语音。"
"$CAPTURE" --dev "$DEVICE" --out "$OUT" --wait 10 --max 12
case "$command" in
    enroll)
        if [ "$replace" -eq 1 ]; then
            exec "$PYTHON" "$ROOT/tools/voiceprint-demo/voiceprint_demo.py" enroll \
                --wav "$OUT" --model "$MODEL" --database "$DB" --name "$name" --replace
        fi
        exec "$PYTHON" "$ROOT/tools/voiceprint-demo/voiceprint_demo.py" enroll \
            --wav "$OUT" --model "$MODEL" --database "$DB" --name "$name"
        ;;
    identify)
        exec "$PYTHON" "$ROOT/tools/voiceprint-demo/voiceprint_demo.py" identify \
            --wav "$OUT" --model "$MODEL" --database "$DB" --threshold "$threshold"
        ;;
esac
