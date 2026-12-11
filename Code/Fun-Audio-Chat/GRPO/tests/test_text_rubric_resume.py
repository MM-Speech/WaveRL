"""Changing a rubric must not silently change optimizer or other reward settings."""
import copy
import json
from pathlib import Path
import unittest

from fac_grpo.checkpointing.resume import validate_resume_config
from fac_grpo.rewards.text_reward import grading_messages

CFG = json.loads((Path(__file__).parents[1] / 'configs/train.json').read_text())


class RubricResumeTests(unittest.TestCase):
    def test_original_inputs_preserved_and_no_score_overridden(self):
        q = 'Say this sentence: "I have been waiting."'
        a = "I've been waiting."
        payload = json.loads(grading_messages(q, a)[1]['content'])
        self.assertEqual(payload['user_request'], q)
        self.assertEqual(payload['assistant_answer'], a)
        self.assertEqual(set(payload), {'user_request', 'assistant_answer'})

    def previous(self):
        old = copy.deepcopy(CFG)
        old['text_reward'].update(rubric_version='request_aware_content_5point_v4',
                                 rubric_sha256='6ca3d9b866bbe40b570b4ee580a1ee914dcd94658e72245f0e86466a24d0d0a3')
        return old

    def test_only_explicit_pinned_transition_is_accepted(self):
        old = self.previous()
        with self.assertRaises(ValueError):
            validate_resume_config(old, CFG)
        validate_resume_config(old, dict(CFG, allow_text_rubric_recovery=True))
        validate_resume_config(CFG, CFG)

    def test_unrelated_changes_remain_forbidden(self):
        old = self.previous()
        for section, field, value in [('text_reward', 'weight', 1.),
                                     ('text_reward', 'max_output_tokens', 2048),
                                     ('text_reward', 'rubric_sha256', 'unverified'),
                                     ('text_reward', 'failure_policy', 'ignore'),
                                     (None, 'learning_rate', 1e-5),
                                     (None, 'data', '/different-data'),
                                     (None, 'wer_weight', 0.)]:
            new = copy.deepcopy(CFG)
            new['allow_text_rubric_recovery'] = True
            (new[section] if section else new)[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_resume_config(old, new)

    def test_unknown_old_rubric_and_old_parse_policy_are_rejected(self):
        for field, value in [('rubric_sha256', 'unknown'), ('max_output_tokens', 384),
                             ('failure_policy', 'unknown')]:
            old = self.previous()
            old['text_reward'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_resume_config(old, dict(CFG, allow_text_rubric_recovery=True))
