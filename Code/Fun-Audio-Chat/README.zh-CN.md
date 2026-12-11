# WaveRL · Fun-Audio-Chat-8B

[English](README.md) | 简体中文

本目录提供 WaveRL Ours 训练与语音对话推理代码。以下命令均在 `Code/Fun-Audio-Chat` 下执行。原实验在 **PPU-ZW810 加速卡**上训练。

## 安装依赖

先激活你自己的干净 Python 3.12 环境，安装与 GPU 匹配的 PyTorch、torchaudio，以及系统音频工具 `ffmpeg`、`sox`。然后执行：

```bash
bash setup.sh
```

安装脚本使用当前 Python 环境，自动处理奖励模型所需的不同依赖版本。后续保持同一 Python 环境即可，无须手动切换或管理多个环境。仓库中的 `../../third_party/` 源码也需要保留。

训练依赖直接列在 [`requirements.txt`](requirements.txt)。声学与语义评分依赖位于 [`GRPO/requirements/`](GRPO/requirements/)，由 `setup.sh` 自动安装。下面的命令只检查依赖版本、模块导入和音频处理，不启动训练：

```bash
bash setup.sh --check
```

编译 `pyworld` 需要 C++ 编译器和 Python 开发头文件。Ubuntu 可执行：`sudo apt-get install build-essential python3-dev ffmpeg sox`。

原训练配置使用 **8 张卡**：6 张用于训练、1 张用于声学评分、1 张用于语义评分，另有 16 个 CPU 音频评分 worker。训练保留 FP32 可训练参数，以及 CPU 上的优化器和参考模型状态，需要足够显存与主机内存。

## 填写模型和数据路径

```bash
cp GRPO/configs/paths.example.json paths.local.json
```

编辑 `paths.local.json`，填写本地模型与训练数据路径。新训练从 **Base** 权重开始。

| 字段 | 对应资源 |
|---|---|
| `student_model` | Fun-Audio-Chat-8B Base 权重 |
| `teacher_model` | Qwen3-TTS-12Hz-1.7B-CustomVoice |
| `asr_model` | Qwen3-ASR-1.7B |
| `text_judge_model` | Qwen3.8-27B，revision 为 `8c0b3d30f3ae96f5c7f774de704bf0ada83e422a` |
| `data` | 训练 JSONL 文件 |
| `vocoder_model` | Fun-CosyVoice3-0.5B-2512 波形解码器 |

论文训练使用 12,000 条样本。每行必须包含 `instruction_text`、`instruction_wav_path`（实际存在的音频绝对路径）以及 `c_x`（表达条件字符串或 `null`）。`id` 可选；缺省时，加载器使用从 0 开始的行索引。在本机使用时，可调整音频路径，保留对应样本。以下仅为**字段格式示例**：

```json
{"id": "example-001", "instruction_text": "User transcript", "instruction_wav_path": "/data/input.wav", "c_x": "Speak with a reassuring tone."}
```

原实验的默认音色资源位于 `../../assets/fun-audio-chat/new_spk2info.pt`，使用相同音色时保持该资源不变。DNSMOS 模型默认位于 `../../third_party/DNS-Challenge/DNSMOS/DNSMOS/sig_bak_ovr.onnx`；如存放在其他位置，可在本地路径文件增加 `dnsmos_model`。

## 启动训练

```bash
bash train.sh
```

脚本自动读取 `paths.local.json`、生成运行配置，并用当前 Python 启动训练。默认训练到 **250 个优化器更新 step**，与论文采用的 checkpoint 对应。权重和日志写入源码目录之外的 `../../outputs/waverl-fun/`。

需要指定显卡或输出目录时：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash train.sh --output-dir /outputs/waverl-fun
```

可先运行 `bash train.sh --dry-run` 检查解析后的路径和配置，不启动训练。修改训练步数用 `--steps N`，指定其他路径配置用 `--paths /path/to/paths.json`。环境路径由脚本自动处理，训练超参数仍保存在 [`GRPO/configs/train.json`](GRPO/configs/train.json)。

| 训练设置 | 数值 |
|---|---:|
| 学习率 | 1e-6，恒定 |
| 优化器 | 按 rank 分片的 CPU FP32 AdamW |
| 学生 worker / 每个输入候选数 / 梯度累积 | 6 / 4 / 4 |
| 每次优化器更新的输入数 / 候选数 | 24 / 96 |
| GRPO clip / KL 系数 | 0.2 / 0.01 |
| 梯度范数上限 | 1.0 |
| 训练生成 token 上限 / 温度 | 1024 / 0.8 |
| 训练种子 / 声码器种子 | 42 / 123 |
| Checkpoint 保存间隔 | 每 10 step，另保存第 1 step |
| 完整数据 epoch / 论文选用 step | 500 / 250 |

训练语言模型和独立语音解码器，冻结输入音频模块。 参数可训练范围和参与损失的 token 掩码分别定义，具体见 `GRPO/src/fac_grpo/policy/`。语义奖励采用 v5；奖励系数、质量约束、精度和 replay 设置均保留在 `GRPO/configs/train.json`。

HF 推理权重保存在 `checkpoints/hf/`，完整训练状态保存在 `checkpoints/state/`。恢复训练：

```bash
bash train.sh --resume ../../outputs/waverl-fun/checkpoints/state/checkpoint-00010
```

如果原运行指定了其他输出目录，恢复时也需传入相同的 `--output-dir`。恢复需要完整优化器和随机数状态，不能只提供 HF 权重。已有运行不会被直接覆盖。

## 启动推理

推理使用**论文 VStyle 评测时的配置**，由 [`inference/settings.json`](inference/settings.json) 单独保存。

```bash
bash infer.sh \
  --checkpoint ../../models/WaveRL-fun \
  --audio /data/question.wav \
  --vocoder-model /models/Fun-CosyVoice3-0.5B-2512 \
  --output-dir ../../outputs/fun-answer
```

输出为 `response.wav`、`response.txt` 和 `result.json`。使用自己训练的模型时，将 `--checkpoint` 指向对应 HF 导出目录即可。权重保存在 `Code/` 外，推理只读取权重。

| 推理设置 | 数值 |
|---|---:|
| 模型精度 | BF16 |
| 最大生成 token 数 | 2048 |
| temperature / top-p | 0.8 / 0.9 |
| repetition penalty | 1.2 |

加载器先恢复训练后的独立语音输出矩阵，再在内存中将推理模型转换为 BF16，并核对导出的全部 1,205 个张量；不能把语音输出矩阵重新与输入嵌入绑定。保留原 SPOKEN 系统提示词及原生波形解码流程。

原生 S2S 示例的生效值也是 `max_new_tokens=2048`、`text_greedy=True`；原生通用常量则是 512 和 `False`。本入口采用前者的采样配置，主要区别在于正确恢复独立训练的语音输出头。`only_crq_sampling=True`、`disable_speech=False`、`force_text_abos=True` 均保持原值。

推理与原评测入口一致，不显式设置随机种子。权重加载和精度转换只发生在内存中，checkpoint 文件作为只读输入使用。

## 源码结构

| 路径 | 用途 |
|---|---|
| `setup.sh` | 安装依赖 |
| `train.sh` | 启动或恢复训练 |
| `infer.sh` | 语音对话推理 |
| `requirements.txt` | 训练依赖入口 |
| `GRPO/configs/` | 实际训练配置和本地路径模板 |
| `GRPO/src/` | 训练、策略、奖励、音频评分、优化器和 checkpoint |
| `native_model/` | 模型结构与解码器源码，不包含权重 |
| `inference/` | VStyle 加载器与生成配置 |
| `GRPO/tests/` | 训练回归测试 |

启动细节由 shell 脚本处理，训练与推理实现仍在 `waverl-train.py` 和 `waverl-infer.py`。
