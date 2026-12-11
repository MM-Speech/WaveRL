"""Verify empty instructions omit prompt tokens while retaining text and speaker."""
from types import SimpleNamespace
import unittest
import torch
from step_grpo.rewards.teacher import Qwen3TTSTeacher


class FakeTalker:
    device = 'cpu'

    def __init__(self):
        self.codec_inputs = []

    def text_projection(self, value):
        return value

    def get_text_embeddings(self):
        return lambda ids: ids.float().unsqueeze(-1).repeat(1, 1, 2)

    def get_input_embeddings(self):
        def embed(ids):
            self.codec_inputs.append(ids.tolist())
            return ids.float().unsqueeze(-1).repeat(1, 1, 2)
        return embed

    def get_rope_index(self, *args):
        raise AssertionError('No model forward is needed for prompt assembly')


class TeacherPromptTests(unittest.TestCase):
    def prompt(self, condition):
        calls = []
        teacher = Qwen3TTSTeacher.__new__(Qwen3TTSTeacher)
        talker = FakeTalker()
        tc = SimpleNamespace(codec_language_id={'english': 101}, spk_id={'vivian': 202},
                             codec_think_id=1, codec_think_bos_id=2, codec_think_eos_id=3,
                             codec_pad_id=4, codec_bos_id=5)
        teacher.model = SimpleNamespace(model=SimpleNamespace(talker=talker, config=SimpleNamespace(
            talker_config=tc, tts_bos_token_id=6, tts_eos_token_id=7, tts_pad_token_id=8)))
        teacher.language, teacher.speaker = 'English', 'Vivian'
        def tokenize(texts, **kwargs):
            calls.extend(texts)
            return SimpleNamespace(input_ids=torch.arange(12).reshape(1, 12))
        teacher.tok = tokenize
        prompt, _ = teacher._build_prompt_embeds('Hello world', condition)
        self.assertIn([[202]], talker.codec_inputs)
        self.assertTrue(any(101 in batch[0] for batch in talker.codec_inputs))
        self.assertIn('Hello world', calls[0])
        return calls, prompt.shape[1]

    def test_empty_instruction_has_no_user_prompt_and_keeps_speaker(self):
        for condition in ['', None, '   ']:
            calls, _ = self.prompt(condition)
            self.assertEqual(len(calls), 1)
            self.assertFalse(any('<|im_start|>user' in text for text in calls))

    def test_nonempty_instruction_adds_only_expression_prompt(self):
        empty_calls, empty_length = self.prompt('')
        calls, length = self.prompt('Speak happily')
        self.assertEqual(calls[0], empty_calls[0])
        self.assertEqual(calls[1], '<|im_start|>user\nSpeak happily<|im_end|>\n')
        self.assertEqual(length - empty_length, 12)


if __name__ == '__main__':
    unittest.main()
