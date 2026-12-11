# WaveRL code

English | [简体中文](README.zh-CN.md)

WaveRL Ours training and speech-to-speech inference, trained on **PPU-ZW810 accelerators**.

| Model | Guide |
|---|---|
| Fun-Audio-Chat-8B | [English](Fun-Audio-Chat/README.md) · [中文](Fun-Audio-Chat/README.zh-CN.md) |
| StepAudio2-mini | [English](StepAudio2-mini/README.md) · [中文](StepAudio2-mini/README.zh-CN.md) |

In either model directory, with your Python 3.12 GPU environment active:

```bash
bash setup.sh
cp GRPO/configs/paths.example.json paths.local.json
# Set model and data paths in paths.local.json.
bash train.sh
```

Inference starts with `bash infer.sh`; each model's guide gives the complete command. The scripts use the active Python environment and resolve launch details automatically.

`Code/` contains source, configuration, tests and documentation. Checkpoints are in `../models/`, voice resources in `../assets/`, and shared reward dependencies in `../third_party/`. Training outputs are written outside `Code/`.

## Layout

Each model uses the same layout. Training, rewards and native model components have separate directories; all launch commands use the active Python environment.

```text
Code/
├── Fun-Audio-Chat/
├── StepAudio2-mini/
└── scripts/

<model>/
    train.sh                 # training entry
    infer.sh                 # inference entry
    setup.sh                 # dependency setup
    requirements.txt         # training dependencies
    GRPO/configs/            # training configuration
    GRPO/src/                # training / policy / rewards / audio / optimizer
    GRPO/tests/              # regression tests
    native_model/            # native model and waveform decoder
    inference/               # VStyle inference configuration
```
