"""Production applies WER to all samples; archived gating stays reproducible."""
import copy
import json
from pathlib import Path
import unittest

from step_grpo.rewards.reward_model import compose_reward, validate_wer_config
from step_grpo.audio.text_normalization import VERSION
from step_grpo.checkpointing.resume import validate_resume_config

CFG = json.loads((Path(__file__).parents[1] / 'configs/train.json').read_text())


def sample(condition, wer=.53):
    return dict(c_x=condition, wer=wer, wer_raw=wer, asr_text='recognized answer',
                teacher_logp_per_token=-5., truncated=True, clipping_fraction=.026,
                dnsmos_crop={'ovrl': 1.5}, activity=dict(no_speech=False,
                leading_non_speech_seconds=.1, trailing_non_speech_seconds=4.,
                internal_gaps_seconds=[2.]))


class CxWerTests(unittest.TestCase):
    def test_production_wer_applies_equally_to_every_condition(self):
        for wer, penalty in [(0., 0.), (.03, 0.), (.13, -.2), (.53, -1.), (1.5, -2.)]:
            for condition in ('', None, ' \t\n', '\u3000', 'Happy', 'Speak slowly'):
                with self.subTest(wer=wer, condition=condition):
                    row = sample(condition, wer)
                    terms = compose_reward(row, CFG)
                    self.assertTrue(row['wer_penalty_enabled'])
                    self.assertAlmostEqual(terms['reward_wer'], penalty)

    def test_production_no_speech_guard_is_independent_of_condition(self):
        for condition in ('', None, 'Happy'):
            row = sample(condition)
            row['activity']['no_speech'] = True
            self.assertEqual(compose_reward(row, CFG)['reward_invalid'], CFG['invalid_reward'] - .53)

    def test_normalization_version_is_validated_and_cannot_change_on_resume(self):
        self.assertEqual(CFG['wer_normalization_version'], VERSION)
        for old_version in ('fac-content-v1', 'fac-content-markdown-v2', 'typo'):
            with self.assertRaisesRegex(ValueError, 'normalization version'):
                validate_wer_config(dict(CFG, wer_normalization_version=old_version))
        for old_version in (None, 'fac-content-v1', 'fac-content-markdown-v2'):
            old = dict(CFG)
            old.pop('wer_normalization_version')
            if old_version is not None:
                old['wer_normalization_version'] = old_version
            with self.assertRaisesRegex(ValueError, 'wer_normalization_version'):
                validate_resume_config(old, CFG)

    def test_empty_variants_keep_measurements_but_remove_penalty(self):
        for condition in ('', None, ' \t\n', '\u3000'):
            with self.subTest(condition=condition):
                row = sample(condition)
                terms = compose_reward(row, dict(CFG, wer_penalty_policy='cx_nonempty_v1'))
                self.assertEqual(terms['reward_wer'], 0.)
                self.assertFalse(row['wer_penalty_enabled'])
                self.assertEqual(row['wer'], .53)
                self.assertEqual(row['wer_raw'], .53)
                self.assertEqual(row['asr_text'], 'recognized answer')
                self.assertAlmostEqual(row['wer_penalty_ungated'], -1.)

    def test_nonempty_preserves_the_exact_old_reward_at_threshold_and_cap(self):
        for wer in (0., .03, .13, .53, 1.5):
            for condition in ('Happy', '  Speak slowly\n'):
                old = compose_reward(sample(condition, wer), dict(CFG, wer_penalty_policy='all_samples_v1'))
                new = compose_reward(sample(condition, wer), dict(CFG, wer_penalty_policy='cx_nonempty_v1'))
                self.assertEqual(new, old)

    def test_empty_changes_only_wer_among_valid_reward_components(self):
        old = compose_reward(sample(''), dict(CFG, wer_penalty_policy='all_samples_v1'))
        new = compose_reward(sample(''), dict(CFG, wer_penalty_policy='cx_nonempty_v1'))
        for key in old:
            if key != 'reward_wer':
                self.assertEqual(old[key], new[key], key)
        self.assertAlmostEqual(sum(new.values()) - sum(old.values()), 1.)

    def test_no_speech_guard_remains_but_empty_has_no_hidden_wer_deduction(self):
        for condition, expected in [('', CFG['invalid_reward']), ('Happy', CFG['invalid_reward'] - .53)]:
            row = sample(condition)
            row['activity']['no_speech'] = True
            result = compose_reward(row, dict(CFG, wer_penalty_policy='cx_nonempty_v1'))
            self.assertEqual(result['reward_invalid'], expected)
            self.assertEqual(result['reward_wer'], 0.)

    def test_absent_policy_preserves_legacy_behavior(self):
        cfg = dict(CFG)
        cfg.pop('wer_penalty_policy', None)
        self.assertEqual(compose_reward(sample(''), cfg),
                         compose_reward(sample(''), dict(cfg, wer_penalty_policy='all_samples_v1')))

    def test_unsupported_policy_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported WER'):
            compose_reward(sample(''), dict(CFG, wer_penalty_policy='typo'))

    def test_resume_cannot_silently_change_wer_objective(self):
        old = dict(CFG)
        old.pop('wer_penalty_policy', None)
        with self.assertRaisesRegex(ValueError, 'wer_penalty_policy'):
            validate_resume_config(old, dict(CFG, wer_penalty_policy='cx_nonempty_v1'))

    def test_production_ours_enables_all_sample_wer_without_changing_text_reward(self):
        self.assertEqual(CFG['wer_penalty_policy'], 'all_samples_v1')
        self.assertTrue(CFG['train_backbone'])
        self.assertTrue(CFG['text_reward']['enabled'])
        self.assertEqual(CFG['text_reward']['weight'], .5)


if __name__ == '__main__':
    unittest.main()
