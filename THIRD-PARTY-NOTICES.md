# Third-party components and model notices

This repository does not include third-party runtime binaries or model weights.

- **sherpa-onnx** is used as the inference runtime. See the upstream repository and its Apache-2.0 license: <https://github.com/k2-fsa/sherpa-onnx>.
- **CAMPPlus** weights are downloaded separately from the sherpa-onnx speaker-recognition model release. The release states that each model can have its own license; review the model's accompanying terms before use or redistribution: <https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models> and <https://github.com/modelscope/3D-Speaker>.
- Optional Matcha TTS weights used by the offline smoke test are also obtained separately. Check the model card and terms for the exact model release you use.

Do not assume that the license for a runtime or source repository automatically covers its separately published model weights.
