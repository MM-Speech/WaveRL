#!/usr/bin/env python3
"""使用 WaveRL 最终 VStyle 配置，运行 Fun-Audio-Chat 语音输入、文本与语音输出。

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
DEFAULT_CHECKPOINT = RELEASE_DIR / "models" / "WaveRL-fun"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help="WaveRL Fun-Audio-Chat 的 HF checkpoint 目录。",
    )
    parser.add_argument("--audio", required=True, help="用户输入的音频文件。")
    parser.add_argument(
        "--output-dir", required=True, help="回答音频和文本的保存目录。"
    )
    parser.add_argument(
        "--vocoder-model",
        required=True,
        help="Fun-CosyVoice3-0.5B-2512 目录，用于将语音 token 解码为波形。",
    )
    parser.add_argument("--device", default="cuda:0", help="语言模型和语音头的设备。")
    parser.add_argument(
        "--speaker-embedding",
        default=str(RELEASE_DIR / "assets/fun-audio-chat/new_spk2info.pt"),
        help="原评测使用的说话人资源文件。",
    )
    return parser.parse_args()


def prepare_runtime(output_dir, vocoder_model):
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

    os.environ["WAVERL_COSYVOICE_MODEL"] = str(vocoder_model)

    # 模型代码、训练兼容工具都来自当前开源副本。
    sys.path[:0] = [
        str(MODEL_CODE_DIR / "inference"),
        str(MODEL_CODE_DIR / "native_model"),
        str(MODEL_CODE_DIR / "GRPO" / "src"),
    ]


def main():
    args = parse_args()
    checkpoint = Path(args.checkpoint).resolve()
    input_audio = Path(args.audio).resolve()
    output_dir = Path(args.output_dir).resolve()
    vocoder_model = Path(args.vocoder_model).resolve()

    # 1. 配置环境，再导入模型依赖。
    prepare_runtime(output_dir, vocoder_model)
    os.environ["WAVERL_SPEAKER_EMBEDDING"] = str(
        Path(args.speaker_embedding).expanduser().resolve()
    )

    import soundfile as sf
    import torch

    from default_config import get_default_config
    from fac_grpo.utils.compat import available_onnx_providers
    from native_infer import infer_one
    from trained_fac_loader import load_trained_fac
    from utils.cosyvoice_detokenizer import get_audio_detokenizer

    # 2. 读取 fac-ours-250step-bf16 的实际 VStyle 参数。
    #    参数来自该次评测的 protocol.json，保存在 inference/settings.json。
    #    max_new_tokens=2048, temperature=0.8, top_p=0.9,
    #    repetition_penalty=1.2, text_greedy=True。
    inference_config = get_default_config()

    # 3. 加载训练后的模型，再加载语音 token -> 波形的解码器。
    #    与官方 Base 示例的主要差别是加载方式：必须保留训练后独立的
    #    语音输出矩阵，不能重新与输入嵌入绑定；加载后统一使用 BF16。
    #    loader 同时应用上述生成参数，并逐张量核对 checkpoint。
    model, processor, loading_verification = load_trained_fac(
        str(checkpoint),
        args.device,
    )

    with available_onnx_providers():
        vocoder = get_audio_detokenizer()

    # 4. 输入只有用户音频。沿用评测时的原生生成和波形解码流程。
    #    不在此设置随机种子，与原评测入口一致。
    with torch.inference_mode():
        response_text, response_waveform, speech_tokens = infer_one(
            model,
            processor,
            vocoder,
            str(input_audio),
            inference_config["generation"]["max_new_tokens"],
        )

    if response_waveform is None:
        raise RuntimeError("No speech tokens were generated")

    # 5. 保存音频、文本，以及本次实际使用的配置和加载核验结果。
    waveform = response_waveform.detach().cpu().squeeze(0).numpy()
    sf.write(output_dir / "response.wav", waveform, vocoder.sample_rate)
    (output_dir / "response.txt").write_text(response_text + "\n")

    inference_config.update(
        execution_entrypoint="native_infer.infer_one",
        loader_policy=loading_verification["loader_policy"],
    )
    result = {
        "checkpoint": str(checkpoint),
        "input_audio": str(input_audio),
        "response_text": response_text,
        "response_audio_path": "response.wav",
        "speech_tokens": speech_tokens,
        "sample_rate": vocoder.sample_rate,
        "inference_config": inference_config,
        "model_loading": loading_verification,
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )

    print(response_text)
    print(output_dir / "response.wav")


if __name__ == "__main__":
    main()
