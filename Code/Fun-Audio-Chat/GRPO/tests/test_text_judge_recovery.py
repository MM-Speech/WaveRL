"""A malformed judge response must not discard a complete training update."""
import copy
from collections import OrderedDict
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from fac_grpo.checkpointing.resume import validate_resume_config
from fac_grpo.rewards.text_judge import QwenTextJudge
from fac_grpo.rewards.text_reward import resolve_judgment, apply_text_rewards
from fac_grpo.utils.telemetry import summarize
from test_text_reward import record

CFG = json.loads((Path(__file__).parents[1] / 'configs/train.json').read_text())


class TextJudgeRecoveryTests(unittest.TestCase):
    def test_unfinished_actual_failure_prose_is_neutral_without_inferred_score(self):
        raw = '<reason>The list itself is correct. I will score 4'
        result = resolve_judgment(raw, output_truncated=True)
        self.assertEqual(result['score'], 3)
        self.assertEqual(result['status'], 'fallback')
        self.assertEqual(result['fallback_reason'], 'truncated_output')
        self.assertEqual(result['raw_response'], raw)

    def test_missing_invalid_and_ambiguous_tags_are_neutral(self):
        for raw in ['', '4', '<reason>Done.</reason><score>5.0</score>',
                    '<reason>Done.</reason><score>5</score><score>1</score>']:
            with self.subTest(raw=raw):
                result = resolve_judgment(raw)
                self.assertEqual(result['score'], 3)
                self.assertEqual(result['fallback_reason'], 'invalid_structure')

    def test_complete_grade_is_used_even_if_eos_is_missing(self):
        result = resolve_judgment('<reason>Complete.</reason><score>5</score>', True)
        self.assertEqual(result['score'], 5)
        self.assertEqual(result['status'], 'ok')
        self.assertTrue(result['output_truncated'])

    def test_mixed_generation_batch_survives_one_truncated_output(self):
        class Input:
            def __init__(self): self.tensor = torch.ones(2, 3, dtype=torch.long)
            @property
            def shape(self): return self.tensor.shape
            def to(self, device): return self.tensor
        class Batch(dict):
            @property
            def input_ids(self): return self['input_ids']
        judge = QwenTextJudge.__new__(QwenTextJudge)
        judge.cfg = CFG['text_reward']
        judge.torch, judge.calls = torch, 0
        judge.tokenizer = Mock(return_value=Batch(input_ids=Input(), attention_mask=Input()))
        judge.tokenizer.pad_token_id = 0
        judge.tokenizer.apply_chat_template.return_value = 'prompt'
        judge.tokenizer.batch_decode.return_value = [
            '<reason>I will score 4', '<reason>Correct.</reason><score>5</score>']
        judge.model = Mock(generation_config=SimpleNamespace(eos_token_id=99))
        judge.model.generate.return_value = torch.tensor([[1, 1, 1, 4, 4], [1, 1, 1, 4, 99]])
        results = judge._score_batch([('question', 'answer A'), ('question', 'answer B')])
        self.assertEqual([r['score'] for r in results], [3, 5])
        self.assertEqual([r['status'] for r in results], ['fallback', 'ok'])
        self.assertEqual(judge.model.generate.call_args.kwargs['max_new_tokens'], 1024)

    def test_fallback_is_zero_bonus_and_visible_in_metrics(self):
        rows = [dict(record(i), duration=2, truncated=False, microstep=81, text='answer') for i in range(2)]
        grades = [dict(rank=0, candidate=0, **resolve_judgment('<reason>unfinished', True)),
                  dict(rank=0, candidate=1, **resolve_judgment('<reason>Correct.</reason><score>5</score>'))]
        scored = apply_text_rewards(rows, grades, CFG)
        self.assertEqual(scored[0]['reward'], rows[0]['reward'])
        self.assertEqual(scored[0]['reward_text'], 0)
        self.assertEqual(scored[0]['text_judge_status'], 'fallback')
        metrics = summarize(scored, [], 21, 1, 504, 12000, 4)
        self.assertEqual(metrics['text_judge/fallback_fraction'], .5)
        self.assertEqual(metrics['text_judge/score_mean'], 4)
        self.assertEqual(metrics['reward/component_sum_error'], 0)
        grades[0]['score'] = 5
        with self.assertRaises(ValueError): apply_text_rewards(rows, grades, CFG)

    def test_fallback_survives_speculation_and_cache(self):
        judge = QwenTextJudge.__new__(QwenTextJudge)
        judge.cfg = CFG['text_reward']
        judge.cache, judge.calls, judge.cache_hits = OrderedDict(), 0, 0
        judge._score_batch = Mock(return_value=[resolve_judgment('<reason>unfinished', True)])
        rows = [dict(rank=0, candidate=0, instruction_text='Question', text='Answer', valid=True, duration=2)]
        judge.begin_speculative(rows)
        result = judge.finish_speculative(rows)['judgments'][0]
        self.assertEqual(result['status'], 'fallback')
        cached = judge.score_many(rows)[0]
        self.assertEqual(cached['status'], 'fallback')
        self.assertEqual(cached['score'], 3)
        self.assertTrue(cached['cache_hit'])
        judge._score_batch.assert_called_once()

    def test_explicit_resume_exception_is_limited_to_this_judge_recovery(self):
        old = copy.deepcopy(CFG)
        old['text_reward']['max_output_tokens'] = 384
        old['text_reward'].pop('failure_policy')
        with self.assertRaises(ValueError): validate_resume_config(old, CFG)
        current = dict(CFG, allow_text_judge_recovery=True)
        validate_resume_config(old, current)
        validate_resume_config(current, current)
        for section, field, value in [('text_reward', 'weight', 1),
                                     ('text_reward', 'rubric_sha256', 'changed'),
                                     ('text_reward', 'failure_policy', 'ignore'),
                                     (None, 'learning_rate', 1e-5),
                                     (None, 'wer_weight', 0),
                                     (None, 'student_prompt_policy', 'changed')]:
            changed = copy.deepcopy(current)
            (changed[section] if section else changed)[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_resume_config(old, changed)


if __name__ == '__main__':
    unittest.main()
