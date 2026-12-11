#!/usr/bin/env python3
"""使用 WaveRL 最终 VStyle 配置，运行 StepAudio2-mini 语音输入、文本与语音输出。

运行方式见 README.md；完整采样参数见 inference/settings.json。
main() 按照运行顺序展开：配置环境、加载模型、生成回答、保存结果。
"""

import argparse
import json
import os
import sys
from pathlib import Path


MODEL_CODE_DIR = Path(__file__).resolve().parent
RELEASE_DIR = MODEL_CODE_DIR.parents[1]
DEFAULT_CHECKPOINT = RELEASE_DIR / "models" / "WaveRL-step"
INFERENCE_SETTINGS = MODEL_CODE_DIR / "inference" / "settings.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help="WaveRL StepAudio2-mini 的 HF checkpoint 目录，包含 token2wav/。",
    )
    parser.add_argument("--audio", required=True, help="用户输入的音频文件。")
    parser.add_argument(
        "--output-dir", required=True, help="回答音频和文本的保存目录。"
    )
    parser.add_argument(
        "--speaker-wav",
        default=str(RELEASE_DIR / "assets/stepaudio2-mini/default_female.wav"),
        help="原评测使用的默认女声参考音频。",
    )
    return parser.parse_args()


def prepare_runtime(output_dir):
    """在导入模型库之前设置依赖路径；缓存写入输出目录。"""
    output_dir.mkdir(parents=True, exist_ok=True)

    cache_directories = {
        "HF_HOME": "hf",
        "HF_MODULES_CACHE": "hf/modules",
        "TORCH_HOME": "torch",
        "XDG_CACHE_HOME": "xdg",
        "NUMBA_CACHE_DIR": "numba",
    }
    for variable, directory in cache_directories.items():
        os.environ[variable] = str(output_dir / ".cache" / directory)

    # 评测使用 inference/native/ 的 StepAudio2 与 Token2wav。
    # native_model/ 提供其依赖；训练用解码器也在该目录，两者不要混用。
    sys.path[:0] = [
        str(MODEL_CODE_DIR / "inference" / "native"),
        str(MODEL_CODE_DIR / "native_model"),
    ]


def use_evaluation_audio_io():
    """沿用原评测 worker 的 SoundFile 读写方式，输出 PCM_16 WAV。"""
    import soundfile as sf
    import torch
    import torchaudio

    def load_audio(uri, *, backend=None):
        samples, sample_rate = sf.read(uri, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(samples.T.copy())
        return waveform, sample_rate

    def save_audio(uri, waveform, sample_rate, *, format=None):
        samples = waveform.detach().cpu().T.numpy()
        sf.write(uri, samples, sample_rate, format=format, subtype="PCM_16")

    torchaudio.load = load_audio
    torchaudio.save = save_audio


def main():
    args = parse_args()
    checkpoint = Path(args.checkpoint).resolve()
    input_audio = Path(args.audio).resolve()
    output_dir = Path(args.output_dir).resolve()

    # 1. 配置环境，再导入模型依赖。
    prepare_runtime(output_dir)

    import torch

    use_evaluation_audio_io()

    from stepaudio2 import StepAudio2
    from token2wav import Token2wav

    # 2. 读取 stepaudio-ours-150step-repetition_penalty-1_2 的 VStyle 参数。
    #    参数来自该次评测的 run_config.json，保存在 inference/settings.json。
    #    与原生 S2S 示例的主要区别：repetition_penalty 从 1.05 改为 1.2。
    #    保持 max_new_tokens=4096, temperature=0.7, top_p=0.9, do_sample=True。
    inference_config = json.loads(INFERENCE_SETTINGS.read_text())
    generation_config = inference_config["generation"]

    # 3. 加载 BF16 模型和评测用波形解码器。
    #    Token2wav 保持 float16=False，使用原评测的默认女声音色。
    model = StepAudio2(str(checkpoint))
    vocoder = Token2wav(
        str(checkpoint / "token2wav"),
        float16=inference_config["decoder_float16"],
    )
    speaker_audio = Path(args.speaker_wav).expanduser().resolve()

    # 4. 构造原生对话：system -> 用户音频 -> assistant 的 <tts_start>。
    #    eot=False 表示 assistant 这一轮尚未结束，模型继续生成文本与语音。
    messages = [
        {"role": "system", "content": inference_config["system"]},
        {
            "role": "human",
            "content": [{"type": "audio", "audio": str(input_audio)}],
        },
        {
            "role": "assistant",
            "content": inference_config["assistant_prefill"],
            "eot": inference_config["assistant_eot"],
        },
    ]

    # 5. 原生交错生成，然后把语音 token 解码为 WAV。
    #    不在此设置随机种子，与原评测入口一致。
    with torch.inference_mode():
        generated_tokens, response_text, speech_tokens = model(
            messages,
            **generation_config,
        )

        if not speech_tokens:
            raise RuntimeError("No speech tokens were generated")

        response_audio = vocoder(speech_tokens, prompt_wav=str(speaker_audio))

    # 6. 保存音频、文本和本次实际使用的生成配置。
    (output_dir / "response.wav").write_bytes(response_audio)
    (output_dir / "response.txt").write_text(response_text + "\n")

    result = {
        "checkpoint": str(checkpoint),
        "input_audio": str(input_audio),
        "response_text": response_text,
        "response_audio_path": "response.wav",
        "tokens": generated_tokens,
        "speech_tokens": speech_tokens,
        "generation": generation_config,
        "model_precision": inference_config["model_precision"],
        "decoder_float16": inference_config["decoder_float16"],
        "explicit_seed": inference_config["explicit_seed"],
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )

    print(response_text)
    print(output_dir / "response.wav")


if __name__ == "__main__":
    main()
