#!/usr/bin/env python3
"""Generate synthetic Matcha speech and verify the voiceprint demo without ALSA."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from voiceprint_demo import DemoError  # noqa: E402


PHRASES = [
    ("enroll", "你好，我是小瑞声纹识别演示。请记住我的声音。"),
    ("same-1", "今天天气不错，我们来做一次本地语音测试。"),
    ("same-2", "声纹向量保存在设备本机，不需要连接网络。"),
    ("same-3", "这是一段由小瑞中文语音合成生成的测试音频。"),
]


def tts_config(model_dir: Path, threads: int, rule_fsts: str):
    from sherpa_onnx import (
        OfflineTts,
        OfflineTtsConfig,
        OfflineTtsMatchaModelConfig,
        OfflineTtsModelConfig,
    )

    acoustic = sorted(model_dir.glob("model*.onnx"))
    vocoder = sorted(model_dir.glob("hifigan*.onnx")) or sorted(model_dir.glob("vocoder*.onnx"))
    required = [model_dir / "lexicon.txt", model_dir / "tokens.txt"]
    missing = [str(p) for p in required if not p.is_file()]
    if not acoustic or not vocoder or missing:
        raise DemoError(
            f"Matcha 模型目录不完整: {model_dir}; 缺少 {', '.join(missing) if missing else 'acoustic/vocoder ONNX'}"
        )
    matcha = OfflineTtsMatchaModelConfig(
        acoustic_model=str(acoustic[0]),
        vocoder=str(vocoder[0]),
        lexicon=str(model_dir / "lexicon.txt"),
        tokens=str(model_dir / "tokens.txt"),
        dict_dir=str(model_dir / "dict"),
    )
    config = OfflineTtsConfig(
        model=OfflineTtsModelConfig(matcha=matcha, num_threads=threads),
        rule_fsts=rule_fsts,
    )
    return OfflineTts(config)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matcha-dir", type=Path, required=True, help="Matcha 中文 TTS 模型目录")
    p.add_argument("--voiceprint-model", type=Path, required=True, help="CAMPPlus ONNX 模型")
    p.add_argument("--output", type=Path, default=Path("/tmp/xiaorui-voiceprint-offline"))
    p.add_argument("--threshold", type=float, default=0.62)
    p.add_argument("--sid", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--ffmpeg", default="ffmpeg")
    args = p.parse_args()
    if not np.isfinite(args.threshold) or not 0.0 <= args.threshold <= 1.0:
        p.error("--threshold 必须在 0 到 1 之间")
    ffmpeg = shutil.which(args.ffmpeg)
    if not ffmpeg:
        p.error(f"找不到 ffmpeg: {args.ffmpeg}")

    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        matcha = tts_config(args.matcha_dir, args.threads, ",".join(
            str(path) for path in sorted(args.matcha_dir.glob("*.fst"))))
        wav_paths: list[Path] = []
        for label, text in PHRASES:
            generated = matcha.generate(text, sid=args.sid, speed=1.0)
            samples = np.asarray(generated.samples, dtype=np.float32).reshape(-1)
            if samples.size == 0 or not np.isfinite(samples).all():
                raise DemoError(f"Matcha 合成无效音频: {label}")
            # Matcha returns normalized float PCM. Write an intermediate WAV;
            # ffmpeg performs the production-quality resample to 16 kHz mono.
            pcm16 = np.clip(samples, -1.0, 1.0)
            pcm16 = np.rint(pcm16 * 32767.0).astype("<i2")
            intermediate = args.output / f".{label}-source.wav"
            with wave.open(str(intermediate), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(int(generated.sample_rate))
                out.writeframes(pcm16.tobytes())
            final = args.output / f"{label}.wav"
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-i", str(intermediate),
                 "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(final)],
                check=True,
            )
            intermediate.unlink()
            wav_paths.append(final)
            print(f"TTS {label}: {text} -> {final} ({len(pcm16) / generated.sample_rate:.2f}s 原始音频)")

        results = []
        passed = True
        cli = Path(__file__).with_name("voiceprint_demo.py")
        with tempfile.TemporaryDirectory(prefix="xiaorui-voiceprint-db-") as db_dir:
            enrollment = subprocess.run(
                [sys.executable, str(cli), "enroll", "--wav", str(wav_paths[0]),
                 "--model", str(args.voiceprint_model), "--database", db_dir,
                 "--name", "matcha_demo", "--threads", str(args.threads)],
                check=False, capture_output=True, text=True,
            )
            if enrollment.returncode != 0:
                raise DemoError(f"声纹 CLI 注册失败: {enrollment.stderr or enrollment.stdout}")
            for (label, text), path in zip(PHRASES, wav_paths):
                check = subprocess.run(
                    [sys.executable, str(cli), "identify", "--wav", str(path),
                     "--model", str(args.voiceprint_model), "--database", db_dir,
                     "--threshold", str(args.threshold), "--threads", str(args.threads)],
                    check=False, capture_output=True, text=True,
                )
                output = (check.stdout + "\n" + check.stderr).strip()
                score_match = re.search(r"相似度:\s*([0-9.]+)", output)
                if check.returncode not in (0, 3) or not score_match:
                    raise DemoError(f"声纹 CLI 识别失败 ({label}): {output}")
                score = float(score_match.group(1))
                accepted = check.returncode == 0
                if not accepted:
                    passed = False
                results.append({
                    "id": label,
                    "text": text,
                    "wav": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "cosine_to_enroll": round(score, 6),
                    "threshold": args.threshold,
                    "match": accepted,
                })
                print(f"{'PASS' if accepted else 'FAIL'} {label}: cosine={score:.4f} threshold={args.threshold:.2f}")

        report = {
            "test": "synthetic_same_tts_voice_smoke_test",
            "tts": "sherpa-onnx Matcha Chinese, sid=%d, speed=1.0" % args.sid,
            "speaker_model": args.voiceprint_model.name,
            "sample_rate": 16000,
            "reference": "enroll.wav",
            "results": results,
            "note": "合成语音只验证离线音频到声纹向量的代码链路，不代表真实麦克风条件下的识别率。",
        }
        report_path = args.output / "report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"报告: {report_path}")
        return 0 if passed else 1
    except (DemoError, OSError, subprocess.CalledProcessError, RuntimeError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
