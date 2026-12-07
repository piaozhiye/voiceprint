#!/usr/bin/env python3
"""Small local speaker-verification demo using sherpa-onnx CAMPPlus embeddings.

Audio input is a WAV captured by the project's ALSA/VAD recorder (16 kHz,
mono, signed 16-bit PCM). Enrollment vectors stay on the device as JSON.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import re
import sys
import tempfile
import wave
from pathlib import Path
from typing import Sequence


SAMPLE_RATE = 16_000
MIN_AUDIO_SECONDS = 1.5


class DemoError(Exception):
    pass


def read_samples(path: Path) -> array.array:
    try:
        with wave.open(str(path), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (
                SAMPLE_RATE, 1, 2, "NONE"
            ):
                raise DemoError("音频必须是 16 kHz、单声道、S16_LE PCM WAV")
            raw = wav.readframes(wav.getnframes())
    except (OSError, EOFError, wave.Error) as exc:
        raise DemoError(f"无法读取 WAV: {exc}") from exc

    if len(raw) < int(SAMPLE_RATE * MIN_AUDIO_SECONDS) * 2:
        raise DemoError(f"录音太短，至少需要 {MIN_AUDIO_SECONDS:.1f} 秒有效语音")
    pcm = array.array("h")
    pcm.frombytes(raw)
    if sys.byteorder != "little":
        pcm.byteswap()
    # Reject near-silence rather than persisting an unhelpful embedding.
    rms = math.sqrt(sum(sample * sample for sample in pcm) / len(pcm))
    if rms < 80:
        raise DemoError("录音音量过低或近似静音，请检查麦克风和 ALSA 设备")
    return pcm


def load_extractor(model_path: Path, threads: int):
    if not model_path.is_file():
        raise DemoError(f"找不到声纹模型: {model_path}")
    try:
        import sherpa_onnx
    except ImportError as exc:
        raise DemoError("缺少 sherpa-onnx Python 运行库") from exc
    try:
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model_path), num_threads=threads, provider="cpu"
        )
        return sherpa_onnx.SpeakerEmbeddingExtractor(config)
    except Exception as exc:
        raise DemoError(f"加载 CAMPPlus 模型失败: {exc}") from exc


def embed(extractor, wav_path: Path) -> list[float]:
    samples = read_samples(wav_path)
    try:
        stream = extractor.create_stream()
        stream.accept_waveform(SAMPLE_RATE, array.array("f", (s / 32768.0 for s in samples)))
        vector = extractor.compute(stream)
    except Exception as exc:
        raise DemoError(f"声纹向量计算失败: {exc}") from exc
    if vector is None or len(vector) == 0:
        raise DemoError("模型没有返回有效声纹向量")
    result = [float(value) for value in vector]
    if not all(math.isfinite(value) for value in result):
        raise DemoError("声纹向量包含非有限值")
    return result


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return dot / (norm_a * norm_b)


def speaker_file(database: Path, name: str) -> Path:
    if not re.fullmatch(r"[\w.-]{1,48}", name, flags=re.UNICODE) or name in {".", ".."}:
        raise DemoError("名字只允许中文、字母、数字、下划线、点和短横线")
    return database / f"{name}.json"


def write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(data, out, ensure_ascii=False, separators=(",", ":"))
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def enroll(args) -> int:
    path = speaker_file(args.database, args.name)
    if path.exists() and not args.replace:
        raise DemoError(f"{args.name} 已注册；如需覆盖请加 --replace")
    vector = embed(load_extractor(args.model, args.threads), args.wav)
    write_json_atomic(path, {"format": 1, "name": args.name, "model": "campplus", "vector": vector})
    print(f"已注册: {args.name}（向量维度 {len(vector)}，文件 {path}）")
    return 0


def identify(args) -> int:
    entries = sorted(args.database.glob("*.json"))
    if not entries:
        raise DemoError(f"声纹库为空: {args.database}，先运行 enroll")
    vector = embed(load_extractor(args.model, args.threads), args.wav)
    matches: list[tuple[str, float]] = []
    for path in entries:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            enrolled = data["vector"]
            name = str(data.get("name", path.stem))
        except (OSError, ValueError, KeyError, TypeError):
            print(f"跳过无效注册文件: {path}", file=sys.stderr)
            continue
        if not isinstance(enrolled, list) or not all(
            isinstance(x, (int, float)) and math.isfinite(x) for x in enrolled
        ):
            print(f"跳过无效注册向量: {path}", file=sys.stderr)
            continue
        if len(enrolled) != len(vector):
            print(f"跳过维度不匹配的注册向量: {path}", file=sys.stderr)
            continue
        matches.append((name, cosine(vector, enrolled)))
    if not matches:
        raise DemoError("声纹库中没有有效向量")
    name, score = max(matches, key=lambda item: item[1])
    if score >= args.threshold:
        print(f"识别结果: {name}  相似度: {score:.3f}  阈值: {args.threshold:.3f}")
        return 0
    print(f"未匹配  最佳候选: {name}  相似度: {score:.3f}  阈值: {args.threshold:.3f}")
    return 3


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="小瑞本地 ALSA + sherpa-onnx 声纹识别演示")
    sub = p.add_subparsers(dest="command", required=True)
    for command, handler in (("enroll", enroll), ("identify", identify)):
        q = sub.add_parser(command)
        q.add_argument("--wav", type=Path, required=True, help="ALSA 录音生成的 16 kHz mono PCM WAV")
        q.add_argument("--model", type=Path, required=True, help="CAMPPlus ONNX 模型路径")
        q.add_argument("--database", type=Path, default=Path("./voiceprints"), help="本地声纹库目录")
        q.add_argument("--threads", type=int, default=2)
        q.set_defaults(func=handler)
    sub.choices["enroll"].add_argument("--name", required=True, help="说话人名称")
    sub.choices["enroll"].add_argument("--replace", action="store_true", help="覆盖已有注册")
    sub.choices["identify"].add_argument("--threshold", type=float, default=0.62)
    return p


def main() -> int:
    args = parser().parse_args()
    threshold = getattr(args, "threshold", 0.62)
    if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        print("错误: threshold 范围必须为 0 到 1", file=sys.stderr)
        return 2
    try:
        return args.func(args)
    except DemoError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
