# Copyright (c) 2025, Alibaba Cloud and its affiliates;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Original VStyle infer_one, extracted without body changes."""
import librosa
from utils.cosyvoice_detokenizer import token2wav
from utils.constant import AUDIO_TEMPLATE
from default_config import (
    GENERATION_KWARGS as DEFAULT_S2M_GEN_KWARGS,
    DEFAULT_SYSTEM_PROMPT as SPOKEN_S2M_PROMPT,
)


def infer_one(model, processor, cosyvoice_model, audio_path, max_new_tokens):
    """单条样本：语音指令 -> (回复文本, 回复语音波形, 音频 token 列表)"""
    audio = [librosa.load(audio_path, sr=16000)[0]]
    # 语音指令即用户输入；system 用官方 S2S 示例同款 SPOKEN_S2M_PROMPT
    # （裸 DEFAULT_S2M_PROMPT 实测会让模型忽略指令内容、回复通用问候）
    conversation = [
        {"role": "system", "content": SPOKEN_S2M_PROMPT},
        {"role": "user", "content": AUDIO_TEMPLATE},
    ]
    text = processor.apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=False
    )
    inputs = processor(
        text=text, audio=audio, return_tensors="pt", return_token_type_ids=False
    ).to(model.device)

    gen_kwargs = DEFAULT_S2M_GEN_KWARGS.copy()
    gen_kwargs["max_new_tokens"] = max_new_tokens
    generate_ids, audio_ids = model.generate(**inputs, **gen_kwargs)

    generate_ids = generate_ids[:, inputs.input_ids.size(1) :]
    response_text = processor.decode(generate_ids[0], skip_special_tokens=True)

    audio_token_list = audio_ids[0].tolist()
    # 过滤出有效的语音 token（范围同 infer_s2s.py）
    token_for_cosyvoice = list(filter(lambda x: 0 <= x < 6561, audio_token_list))
    speech = None
    if token_for_cosyvoice:
        speech = token2wav(
            cosyvoice_model,
            token_for_cosyvoice,
            embedding=None,
            token_hop_len=25 * 30,
            pre_lookahead_len=3,
        )
    return response_text, speech, audio_token_list
