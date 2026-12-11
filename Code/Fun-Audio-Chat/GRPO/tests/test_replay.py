"""Regression test against the ACTUAL FAC CRQ decoder on a tiny CPU model."""

import types
import unittest
import torch
from funaudiochat.configuration_funaudiochat import FunAudioChatAudioEncoderConfig
from funaudiochat.modeling_funaudiochat import FunAudioChatDecoder
from fac_grpo.policy.student import SpeechPolicy


class ReplayTests(unittest.TestCase):
    def test_minimum_counts_committed_groups_before_eos_replacement(self):
        config = types.SimpleNamespace(codebook_size=6565, bos_token_id=6561,
                                       eos_token_id=6562, pad_token_id=6563)
        p = SpeechPolicy.__new__(SpeechPolicy)
        p.head = types.SimpleNamespace(config=config, group_size=5)
        p.model = types.SimpleNamespace(generate_speech=torch.tensor([True]),
                                        config=types.SimpleNamespace(audio_config=config))
        p.config = {"min_audio_tokens": 25}
        p.trace, p._speech_started = [], False
        p.action_count, p.speech_action_count = 0, 23
        def fake_forward(head, **kwargs):
            tokens = []
            for i in range(5):
                logits = torch.full((1, 1, 6565), -50.0)
                logits[..., 0 if i < 2 else config.eos_token_id] = 100.0
                logits[..., config.bos_token_id] = 50.0
                tokens.append(head.sampling_step(logits)[0])
            head.crq_generate_tokens = torch.stack(tokens, dim=1)
        p._original_generate = fake_forward
        p._install_capture()
        p.head.crq_generate_forward(inputs_embeds=torch.zeros(1, 1, 1))
        self.assertEqual(p.trace[0]['actions'].tolist(), [[0, 0, 6561, 6561, 6561]])
        self.assertEqual(p.speech_action_count, 25)
        self.assertEqual(p.trace[0]['allow_eos'], [False] * 5)
        p.head.crq_generate_forward(inputs_embeds=torch.zeros(1, 1, 1))
        self.assertTrue((p.trace[1]['actions'] == config.eos_token_id).any())
        self.assertEqual(p.speech_action_count, 25)  # Ending group is not emitted.

    def test_start_markers_are_preserved_without_counting_as_acoustic_frames(self):
        """Official FAC predicts BOS before speech; it must not become waveform."""
        config = types.SimpleNamespace(codebook_size=6565, bos_token_id=6561,
                                       eos_token_id=6562, pad_token_id=6563)
        p = SpeechPolicy.__new__(SpeechPolicy)
        p.head = types.SimpleNamespace(config=config)
        p.model = types.SimpleNamespace(config=types.SimpleNamespace(audio_config=config))
        p.config = {"min_audio_tokens": 25, "speech_temperature": 0.8}
        p._original_generate = None
        p._active_sampling = True
        p.action_count = p.speech_action_count = 0
        p.pending_logps, p.pending_eos = [], []
        p._install_capture()
        logits = torch.full((1, 1, 6565), -50.0)
        logits[..., config.bos_token_id] = 50.0
        for _ in range(10):
            token, _ = p.head.sampling_step(logits)
            self.assertEqual(token.item(), config.bos_token_id)
        self.assertEqual(p.speech_action_count, 0)
        # Even after many BOS actions, EOS must stay masked until actual audio.
        logits[..., config.eos_token_id] = 100.0
        token, _ = p.head.sampling_step(logits)
        self.assertEqual(token.item(), config.bos_token_id)
        p.speech_action_count = 25
        token, _ = p.head.sampling_step(logits)
        self.assertEqual(token.item(), config.eos_token_id)

    def test_cached_sampling_equals_full_replay_and_backpropagates(self):
        self.check_cached_sampling_and_replay(1.0)

    def test_repetition_penalty_preserves_sampling_replay_and_gradients(self):
        self.check_cached_sampling_and_replay(1.2)

    def check_cached_sampling_and_replay(self, repetition_penalty):
        torch.manual_seed(7)
        config = FunAudioChatAudioEncoderConfig(
            output_dim=16,
            group_size=5,
            codebook_size=6565,
            bos_token_id=6561,
            eos_token_id=6562,
            pad_token_id=6563,
            crq_transformer_config={
                "model_type": "qwen3",
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "vocab_size": 100,
            },
        )
        head = FunAudioChatDecoder(config).float().eval()
        p = SpeechPolicy.__new__(SpeechPolicy)
        p.head = head
        p.config = {"min_audio_tokens": 5, "speech_repetition_penalty": repetition_penalty}
        p.model = types.SimpleNamespace(
            generate_speech=torch.tensor([True]), config=types.SimpleNamespace(audio_config=config)
        )
        p._original_generate = type(head).crq_generate_forward
        p._install_capture()
        p.trace = []
        p.action_count = 0
        p.speech_action_count = 0
        p._speech_started = False
        head.crq_past_key_values = None
        head.crq_audio_embeds = None
        head.crq_speech_ids = torch.tensor([[config.bos_token_id]])
        with torch.no_grad():
            for length, active in [(3, False), (1, True), (2, False)]:
                p.model.generate_speech = torch.tensor([active])
                head.crq_generate_forward(inputs_embeds=torch.randn(1, length, 16))
                head.crq_speech_ids = torch.cat([head.crq_speech_ids, head.crq_generate_tokens],dim=-1)
        old = torch.cat([r["old_logp"] for r in p.trace if r["used"]])
        candidate = {"trace": p.trace}
        lp = p.logprobs(candidate)
        torch.testing.assert_close(lp, old, atol=2e-5, rtol=2e-5)
        (-lp.mean()).backward()
        self.assertGreater(head.pre_matching.weight.grad.abs().sum().item(), 0)
        self.assertGreater(head.lm_head.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
