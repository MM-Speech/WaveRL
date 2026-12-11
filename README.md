# WaveRL

**Reinforcement Learning for Expressive Speech Distillation in Large Audio Language Models**

[Project Page](https://leungtianle.github.io/WaveRL/) · [Code](Code/) · [English Guide](Code/README.md) · [中文指南](Code/README.zh-CN.md)

WaveRL transfers expressive speech capabilities from specialized text-to-speech teachers to large audio language models. It bridges different speech tokenizers through waveforms and combines teacher likelihood, semantic rewards, and speech quality constraints to train the student with GRPO. The trained student retains its native speech generation architecture and does not require the external TTS teacher at inference time.

WaveRL 通过波形连接不同语音表示，将专业 TTS 模型的表达能力迁移到大音频语言模型。框架结合声学奖励、语义奖励和语音质量约束进行强化学习训练，支持 **Fun-Audio-Chat-8B** 与 **StepAudio2-mini**。

## Release Progress

- [x] **Paper** — Manuscript ready; arXiv link to follow.
- [x] **[Code](Code/)** — Training and speech-to-speech inference code released.
- [ ] **Model Weights** — Coming soon.
- [ ] **Data** — Coming soon.

## Highlights

- **Two student architectures:** Fun-Audio-Chat-8B and StepAudio2-mini.
- **Improved expressiveness:** VStyle Overall improves by **8.4%** and **9.1%** relative to the respective base models, while largely preserving general speech capabilities.
- **Audio and experiments:** Visit the [project page](https://leungtianle.github.io/WaveRL/) for paired audio examples, the method overview, benchmark results, ablations, and human evaluations.

## Getting Started

| Model | Documentation |
|---|---|
| Fun-Audio-Chat-8B | [English](Code/Fun-Audio-Chat/README.md) · [中文](Code/Fun-Audio-Chat/README.zh-CN.md) |
| StepAudio2-mini | [English](Code/StepAudio2-mini/README.md) · [中文](Code/StepAudio2-mini/README.zh-CN.md) |

The guides cover environment setup, local resource paths, training, and inference. The experiments were trained on **PPU-ZW810 accelerators**.

Website source is in [`docs/`](docs/), published with GitHub Pages.
