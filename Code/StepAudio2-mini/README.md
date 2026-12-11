# WaveRL · StepAudio2-mini

English | [简体中文](README.zh-CN.md)

WaveRL Ours training and speech-to-speech inference. Run the following commands from `Code/StepAudio2-mini`. The experiments were trained on **PPU-ZW810 accelerators**.

## Installation

Activate your own clean Python 3.12 environment. Install matching PyTorch and torchaudio builds for your GPU, plus the system audio tools `ffmpeg` and `sox`. Then run:

```bash
bash setup.sh
```

The setup script installs the training dependencies into the active Python environment and automatically isolates the incompatible reward-model dependencies. Keep this Python environment active when running the commands below. The repository's `../../third_party/` source is also required.

Training dependencies are listed in [`requirements.txt`](requirements.txt). Acoustic and semantic scorer dependencies are in [`GRPO/requirements/`](GRPO/requirements/); `setup.sh` installs them automatically. To recheck package versions, native imports and audio processing without training:

```bash
bash setup.sh --check
```

The production configuration uses **8 GPUs**: 6 for training, 1 for acoustic scoring and 1 for semantic scoring, plus 16 CPU audio workers. It retains FP32 trainable parameters and CPU optimizer/reference states, so provide sufficient GPU and host memory.

## Model and data paths

```bash
cp GRPO/configs/paths.example.json paths.local.json
```

Edit `paths.local.json` to point to your models and training data. A new training run starts from the **Base** checkpoint.

| Key | Local resource |
|---|---|
| `student_model` | StepAudio2-mini Base checkpoint (including `token2wav/`) |
| `teacher_model` | Qwen3-TTS-12Hz-1.7B-CustomVoice |
| `asr_model` | Qwen3-ASR-1.7B |
| `text_judge_model` | Qwen3.8-27B, revision `8c0b3d30f3ae96f5c7f774de704bf0ada83e422a` |
| `data` | Training JSONL manifest |

The JSONL manifest contains 12,000 examples for the paper run. Each row requires `instruction_text`, `instruction_wav_path` (an existing absolute path), and `c_x` (an expressive condition string or `null`). The `id` field is optional; the loader uses the zero-based line index when it is absent. Update audio paths for your own filesystem while preserving the samples. For example, the **schema** is:

```json
{"id": "example-001", "instruction_text": "User transcript", "instruction_wav_path": "/data/input.wav", "c_x": "Speak with a reassuring tone."}
```

The default voice resource is stored at `../../assets/stepaudio2-mini/default_female.wav`. Keep it unchanged to use the paper voice. DNSMOS expects `../../third_party/DNS-Challenge/DNSMOS/DNSMOS/sig_bak_ovr.onnx`; an alternative location can be supplied as `dnsmos_model` in the local paths file.

## Training

```bash
bash train.sh
```

The script reads `paths.local.json`, prepares the configuration and starts training in the current Python environment. The default is **150 optimizer steps**, matching the paper's selected checkpoint. Checkpoints and logs are written to `../../outputs/waverl-step/`, outside the source directory.

To select GPUs or change the output location:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash train.sh --output-dir /outputs/waverl-step
```

Use `bash train.sh --dry-run` to inspect the resolved paths and configuration without training. Override the number of updates with `--steps N`; use `--paths /path/to/paths.json` for another local path file. Runtime settings are resolved automatically; the training hyperparameters remain in [`GRPO/configs/train.json`](GRPO/configs/train.json).

| Training setting | Value |
|---|---:|
| Learning rate | 1e-6, constant |
| Optimizer | Rank-sharded CPU FP32 AdamW |
| Student workers / candidates per input / accumulation | 6 / 4 / 4 |
| Inputs / candidates per optimizer step | 24 / 96 |
| GRPO clip / KL coefficient | 0.2 / 0.01 |
| Gradient norm limit | 1.0 |
| Rollout token limit / temperature | 1024 / 0.7 |
| Training seed / vocoder seed | 42 / 123 |
| Checkpoint cadence | Every 10 steps and the first step |
| Full dataset epoch / selected paper step | 500 / 150 |

The shared Transformer and joint output head are trainable; the audio encoder and adapter remain frozen. Text, speech and generated control-token actions use the native interleaved replay and loss mask. Parameter trainability and action-token masks are separate; their implementations are in `GRPO/src/step_grpo/policy/`. The semantic rubric is v5. Reward coefficients, constraints, precision and replay settings are retained in `GRPO/configs/train.json`.

HF inference exports are under `checkpoints/hf/`; full training states are under `checkpoints/state/`. Resume with:

```bash
bash train.sh --resume ../../outputs/waverl-step/checkpoints/state/checkpoint-00010
```

If the run uses a different output directory, pass the same `--output-dir` when resuming. Resume requires the full optimizer and RNG state, not just an HF export. Existing runs are never silently overwritten.

## Inference

The inference script uses the **paper's VStyle configuration**, separately stored in [`inference/settings.json`](inference/settings.json).

```bash
bash infer.sh \
  --checkpoint ../../models/WaveRL-step \
  --audio /data/question.wav \
  --output-dir ../../outputs/step-answer
```

Outputs are `response.wav`, `response.txt` and `result.json`. To use a newly trained model, point `--checkpoint` to its HF export. Weights remain outside `Code/` and are only read during inference.

| Inference setting | Value |
|---|---:|
| Model precision | BF16 |
| Max generated tokens | 4096 |
| Temperature / top-p | 0.7 / 0.9 |
| Repetition penalty | 1.2 |

The model uses BF16 and the waveform decoder uses `float16=False`. The system prompt is `You are a helpful assistant.`. User input is audio only; the assistant prefix is `<tts_start>` with `eot=False`.

The native S2S example uses `repetition_penalty=1.05`; the paper's VStyle profile uses **1.2**. Both explicitly request 4,096 tokens. Inference imports `inference/native/token2wav.py`; training retains its own decoder in `native_model/token2wav.py`, preserving each original audio I/O path.

No explicit random seed is set for inference, matching the evaluation entry. Model loading and dtype conversion take place in memory; the checkpoint files are read-only inputs.

## Source layout

| Path | Purpose |
|---|---|
| `setup.sh` | Install dependencies |
| `train.sh` | Start or resume training |
| `infer.sh` | Run speech-to-speech inference |
| `requirements.txt` | Training dependency entry |
| `GRPO/configs/` | Production settings and local-path template |
| `GRPO/src/` | Training, policies, rewards, audio scoring, optimizer and checkpoints |
| `native_model/` | Required model architecture and decoder source, without weights |
| `inference/` | VStyle loader and generation settings |
| `GRPO/tests/` | Training regression tests |

The shell scripts handle launch details; the training and inference implementations remain in `waverl-train.py` and `waverl-infer.py`.
