"""SMCL changes aggregation only, with one teacher evaluation per candidate."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
from step_grpo.rewards.reward_model import compose_reward
from step_grpo.rewards.rewards import RewardEvaluator

CFG=json.loads((Path(__file__).parents[1]/'configs/train.json').read_text())


def sample():
    return dict(teacher_logp_per_token=-5.0,wer=0,c_x='Happy speech',truncated=False,
                clipping_fraction=0,dnsmos_crop={'ovrl':3},activity=dict(no_speech=False,
                leading_non_speech_seconds=.1,trailing_non_speech_seconds=.1,max_internal_gap_seconds=.1,internal_gaps_seconds=[.1]))


class ConditionalTests(unittest.TestCase):
    def test_archived_modes_are_rejected_before_loading_models(self):
        for mode in ["condition_gain_v2", "conditional_likelihood_v3", None]:
            config = dict(CFG, reward_mode=mode)
            with self.assertRaises(ValueError):
                compose_reward(sample(), config)
            with self.assertRaises(ValueError):
                RewardEvaluator(config)
        with self.assertRaises(ValueError):
            RewardEvaluator(dict(CFG, log_condition_gain=True))

    def test_teacher_is_raw_conditional_even_outside_old_clip_bounds(self):
        for value in [-5.0,-13.0,-100.0]:
            row=sample();row['teacher_logp_per_token']=value
            terms=compose_reward(row,CFG)
            self.assertEqual(terms['reward_teacher'],value)
            self.assertEqual(sum(terms.values()),value)
            self.assertNotIn('teacher_reward_clipped',row)

    def test_auxiliary_weights_and_total(self):
        row=sample();row.update(wer=.13,truncated=True,clipping_fraction=.026)
        row['dnsmos_crop']['ovrl']=1.5;row['activity']['trailing_non_speech_seconds']=4
        terms=compose_reward(row,CFG)
        self.assertAlmostEqual(terms['reward_wer'],-.2)
        self.assertAlmostEqual(terms['reward_dnsmos'],-.05)
        self.assertAlmostEqual(terms['reward_temporal'],-2.1)
        self.assertAlmostEqual(sum(terms.values()),-8.1)

    def test_baseline_fields_cannot_change_reward(self):
        a=sample();b=copy.deepcopy(a)
        b.update(teacher_logp_neutral=-100,teacher_condition_gain=100)
        self.assertEqual(compose_reward(a,CFG),compose_reward(b,CFG))

    def check_evaluator_condition(self, condition, expected, text='hello'):
        evaluator=RewardEvaluator.__new__(RewardEvaluator)
        evaluator.config=CFG;evaluator.vad=object();evaluator.number_normalizer=lambda text:text
        evaluator.asr=SimpleNamespace(transcribe=lambda wav,sr:'hello')
        evaluator.dnsmos=SimpleNamespace(score=lambda wav,sr:{'ovrl':3,'sig':3,'bak':4})
        evaluator.teacher=Mock(G=16)
        evaluator.teacher.encode.return_value=np.zeros((16,25),dtype=np.int64)
        matrix=np.full((16,25),-5.0)
        matrix[:,13:]=-0.5
        evaluator.teacher.score_details.return_value=dict(full=float(matrix.mean()*16),frames=25,
                                                         groups=matrix.mean(1).tolist(),token_logps=matrix)
        activity=dict(no_speech=False,leading_non_speech_seconds=.1,trailing_non_speech_seconds=.1,
                      max_internal_gap_seconds=0,segments=[{'start':.1,'end':1.9}])
        candidate=dict(text=text,duration=2,wav_path='/unused.wav',c_x=condition,truncated=False)
        waveform=np.r_[np.full(16000,.01,dtype=np.float32),np.zeros(16000,dtype=np.float32)]
        with patch('step_grpo.rewards.rewards.sf.read',return_value=(waveform,16000)),patch('step_grpo.audio.audio_activity.activity',return_value=activity):
            result=evaluator.score_versioned(candidate)
        self.assertEqual(evaluator.teacher.score_details.call_count,1)
        self.assertEqual(evaluator.teacher.score_details.call_args.args[2],expected)
        self.assertEqual(evaluator.teacher.score_details.call_args.args[1], text)
        self.assertEqual(candidate['text'], text)
        self.assertEqual(result['wer'], 0.)
        self.assertEqual(result['reward_wer'], 0.)
        self.assertTrue(result['wer_penalty_enabled'])
        self.assertEqual(result['wer_raw'], 0.)
        self.assertEqual(result['teacher_condition_mode'], 'text_speaker_with_instruction' if expected else 'text_speaker_only')
        self.assertEqual(evaluator.teacher.score.call_count,0)
        np.testing.assert_array_equal(evaluator.teacher.score_details.call_args.args[0],waveform)
        self.assertEqual(result['teacher_logp_per_token'],-5)
        self.assertEqual(result['reward_teacher'],-5)
        self.assertGreater(result['teacher_raw_logp_per_token'],-5)
        self.assertEqual(result['smcl_kept_frames'],13)
        self.assertFalse(any(key in result for key in ['teacher_logp_neutral','teacher_condition_gain']))

    def test_evaluator_calls_teacher_once_with_given_condition(self):
        self.check_evaluator_condition('Read with sadness', 'Read with sadness')

    def test_empty_condition_uses_same_smcl_once_without_default_instruction(self):
        for condition in ['', None, '   ']:
            with self.subTest(condition=condition):
                self.check_evaluator_condition(condition, '')

    def test_nonfinite_teacher_is_rejected(self):
        row=sample();row['teacher_logp_per_token']=float('nan')
        with self.assertRaises(ValueError):compose_reward(row,CFG)

    def test_evaluator_cleans_only_wer_and_keeps_teacher_text(self):
        for condition in ['', None, 'Happy']:
            self.check_evaluator_condition(condition, condition or '',
                text='\"HELLO!\"')


if __name__=='__main__':unittest.main()
