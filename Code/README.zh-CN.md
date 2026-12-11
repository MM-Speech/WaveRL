# WaveRL 代码

[English](README.md) | 简体中文

WaveRL Ours 训练与语音对话推理代码。原实验在 **PPU-ZW810 加速卡**上训练。

| 模型 | 使用说明 |
|---|---|
| Fun-Audio-Chat-8B | [中文](Fun-Audio-Chat/README.zh-CN.md) · [English](Fun-Audio-Chat/README.md) |
| StepAudio2-mini | [中文](StepAudio2-mini/README.zh-CN.md) · [English](StepAudio2-mini/README.md) |

激活自己的 Python 3.12 GPU 环境，在对应模型目录执行：

```bash
bash setup.sh
cp GRPO/configs/paths.example.json paths.local.json
# 编辑 paths.local.json，填写模型和训练数据路径。
bash train.sh
```

推理使用 `bash infer.sh`，完整参数见各模型说明。脚本使用当前 Python 环境，自动处理启动细节。

`Code/` 仅包含源码、配置、测试和文档。权重在 `../models/`，音色资源在 `../assets/`，共享奖励依赖在 `../third_party/`。训练输出保存在 `Code/` 外。

## 目录结构

两个模型使用相同的目录结构。训练、奖励和模型组件分别存放，启动命令统一使用当前 Python 环境。

```text
Code/
├── Fun-Audio-Chat/
├── StepAudio2-mini/
└── scripts/

<model>/
    train.sh                 # 训练入口
    infer.sh                 # 推理入口
    setup.sh                 # 依赖安装
    requirements.txt         # 训练依赖清单
    GRPO/configs/            # 训练配置
    GRPO/src/                # 训练 / 策略 / 奖励 / 音频 / 优化器
    GRPO/tests/              # 回归测试
    native_model/            # 原生模型与波形解码器源码
    inference/               # VStyle 推理配置
```
