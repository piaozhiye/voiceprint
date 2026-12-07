# Local speaker verification demo

A small offline speaker-verification example for Linux and RK3562-class Buildroot devices. It uses [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) with a separately downloaded CAMPPlus ONNX model.

The demo has two paths:

- **WAV path:** register or compare an existing 16 kHz, mono, signed 16-bit PCM WAV. This path does not use ALSA.
- **ALSA path:** capture one utterance with the included `board/xr_capture.c` utility, then run the same local embedding and matching code.

It is standalone and does not connect to a cloud service. It does not change any wake-word, ASR, or conversation pipeline.

> This is a software and integration demo, not an identity-authentication product. Voice embeddings are sensitive biometric data. Get informed consent, protect the local database, and provide deletion controls in any real application.

## How it works

1. The CAMPPlus model converts speech into a speaker embedding (a vector of numbers).
2. `enroll` stores one embedding in a local JSON file.
3. `identify` computes an embedding for a new utterance and compares it with saved embeddings using cosine similarity.
4. The best candidate is returned only if its score reaches the selected threshold.

The default threshold is `0.62` for demonstration only. Calibrate it with genuine and impostor samples recorded on the target microphone and in the target acoustic environment. A score is not proof of identity; this demo has no liveness or anti-spoofing check.

## Requirements

- Python 3 and a `sherpa-onnx` Python package built for the target architecture and Python ABI.
- CAMPPlus ONNX model, obtained separately; this repository does not bundle model weights.
- For raw ALSA capture on the RK3562 AIOT LP4X V10: an AArch64 Buildroot cross-compiler and target `libasound.so.2` at runtime. The example captures directly from the hardware PCM and does not use VQE.
- For the optional offline TTS smoke test: `numpy`, `ffmpeg`, `sherpa-onnx` with Matcha TTS support, and a compatible Chinese Matcha model directory.

Buildroot images often do not provide a compatible `sherpa-onnx` Python package by default. Prepare a package matching the board's Python, libc, and CPU architecture before running the Python CLI.

## Get the CAMPPlus model

Download the ONNX asset from the [sherpa-onnx speaker-recognition release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) and save it as `models/campplus.onnx`. The expected asset is `3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx`.

The source project's download manifest records SHA-256 `f682b514c05d947ee3fa91cd6ec6c5c7543479a128373fa29b1faedccd21fd11` for that asset. Verify the file before use:

```sh
sha256sum models/campplus.onnx
```

The model release notes say model licenses can differ. Check the exact model terms before use or redistribution; see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

## Use existing WAV files (no ALSA)

Input WAV format must be 16 kHz, mono, S16_LE PCM, at least 1.5 seconds of non-silent audio.

Register an example voice:

```sh
python3 tools/voiceprint-demo/voiceprint_demo.py enroll \
  --wav /path/to/enroll.wav \
  --model models/campplus.onnx \
  --database "$HOME/.local/share/voiceprint-demo" \
  --name speaker1
```

Compare another recording:

```sh
python3 tools/voiceprint-demo/voiceprint_demo.py identify \
  --wav /path/to/query.wav \
  --model models/campplus.onnx \
  --database "$HOME/.local/share/voiceprint-demo" \
  --threshold 0.62
```

Use `--replace` when intentionally replacing an existing enrollment with the same name. The database contains biometric embeddings, not just ordinary application settings; keep it local and remove it when no longer needed.

## Build and run the ALSA capture path

Set `AARCH64_CC` to an AArch64 Buildroot compiler available on your host:

```sh
AARCH64_CC=aarch64-buildroot-linux-gnu-gcc \
  tools/voiceprint-demo/build-capture.sh
```

The script builds `board/xz_capture`. It loads the target system's ALSA shared library dynamically, so it does not link against the host's ALSA ABI. Copy the resulting executable and this repository to the target, and ensure target `libasound.so.2` and the selected capture PCM are available.

Register from the raw hardware capture PCM (no VQE):

```sh
XR_VOICEPRINT_MODEL="$PWD/models/campplus.onnx" \
XR_MIC=hw:CARD=rockchipes8388,DEV=0 \
XR_VOICEPRINT_DB="$HOME/.local/share/voiceprint-demo" \
tools/voiceprint-demo/voiceprint-alsa-demo.sh enroll speaker1
```

Identify a later utterance:

```sh
XR_VOICEPRINT_MODEL="$PWD/models/campplus.onnx" \
XR_MIC=hw:CARD=rockchipes8388,DEV=0 \
XR_VOICEPRINT_DB="$HOME/.local/share/voiceprint-demo" \
tools/voiceprint-demo/voiceprint-alsa-demo.sh identify 0.62
```

Environment overrides:

| Variable | Default | Purpose |
| --- | --- | --- |
| `XR_VOICEPRINT_MODEL` | `models/campplus.onnx` | CAMPPlus ONNX model path |
| `XR_VOICEPRINT_DB` | `$HOME/.local/share/voiceprint-demo` | Local embedding database directory |
| `XR_MIC` | `hw:CARD=rockchipes8388,DEV=0` | Raw ALSA capture PCM; no VQE processing |
| `XR_CAPTURE_BIN` | `board/xz_capture` | Capture program path |
| `XR_VOICEPRINT_WAV` | `/tmp/xiaorui-voiceprint.wav` | Temporary capture WAV path |
| `PYTHON` | `python3` | Python executable |
| `XZ_VAD_MARGIN` | `7` dB | Raw-capture VAD threshold above the measured ambient noise |

The default device is specific to the RK3562 AIOT LP4X V10 ES8388 sound card. For another board, set `XR_MIC` to its raw ALSA hardware PCM after checking `arecord -l` and the device's supported formats. Do not select a VQE plugin when reproducing this raw-capture test.

## Offline TTS smoke test (no ALSA, no playback)

The script synthesizes four Chinese phrases using a single Matcha voice, resamples each to 16 kHz mono WAV, registers the first, and compares all four:

```sh
python3 -m pip install numpy
python3 tools/voiceprint-demo/verify-offline-tts.py \
  --matcha-dir /path/to/matcha-icefall-zh-baker \
  --voiceprint-model models/campplus.onnx \
  --output /tmp/voiceprint-offline
```

The output directory contains WAV files and `report.json`; do not commit those generated files. All phrases use the same synthetic TTS voice, so a passing result only checks the offline software path (TTS WAV → embedding → similarity), not real-speaker accuracy or microphone performance.

## Tests

Run the model-independent unit tests:

```sh
python3 -m unittest discover -s tools/voiceprint-demo -p 'test_*.py' -v
```

The tests cover WAV format and duration checks, cosine similarity, and speaker-name validation. The TTS smoke test is a separate integration check and requires the models and runtime listed above.

## License

The original demo code in this repository is released under the MIT License; see [LICENSE](LICENSE). Third-party runtimes and model weights retain their respective licenses.
