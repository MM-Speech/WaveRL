"""SMCL measures internal pauses without an independent internal-pause cost."""
import json
from pathlib import Path
import unittest
from step_grpo.audio.pauses import pause_cost, validate_pause_config
from step_grpo.rewards.reward_model import compose_reward
CONFIG = json.loads((Path(__file__).parents[1] / 'configs/train.json').read_text())

def sample(gaps, leading=.1, trailing=.2):
    return dict(c_x='Natural conversation', wer=0., teacher_logp_per_token=-5.,
                dnsmos_crop={'ovrl': 3.}, truncated=False, clipping_fraction=0.,
                activity=dict(no_speech=False, leading_non_speech_seconds=leading,
                              trailing_non_speech_seconds=trailing, internal_gaps_seconds=gaps))

class PauseTests(unittest.TestCase):
    def test_removed_internal_penalty_cannot_be_reenabled_by_stale_config(self):
        with self.assertRaises(ValueError):
            validate_pause_config(dict(CONFIG, internal_pause={'absolute_cap': .1}))
        with self.assertRaises(ValueError):
            validate_pause_config(dict(CONFIG, pause_policy_version='edges_and_internal_budget_v2'))

    def test_internal_pauses_are_measured_but_free(self):
        for gaps in [[], [.2], [1., 1., 1.], [5., 10.]]:
            row = sample(gaps)
            self.assertEqual(pause_cost(row, CONFIG), 0.)
            self.assertEqual(row['internal_pause_seconds'], sum(gaps))
            self.assertEqual(row['internal_pause_count'], len(gaps))
            self.assertEqual(row['internal_pause_excess_seconds'], 0.)
            self.assertEqual(compose_reward(row, CONFIG)['reward_temporal'], 0.)

    def test_only_edges_above_half_a_second_cost(self):
        self.assertEqual(pause_cost(sample([], .5, .5), CONFIG), 0.)
        self.assertAlmostEqual(pause_cost(sample([8.], .7, .9), CONFIG), .6)

    def test_instructions_do_not_change_budgets(self):
        for condition in ['Sad', 'Speak very slowly', 'Pause between every word']:
            row = sample([3.], .8, .8); row['c_x'] = condition
            self.assertAlmostEqual(pause_cost(row, CONFIG), .6)
            self.assertEqual(row['pause_budgets_seconds'], [.5, .5, None])

    def test_capped_edge_split_matches_single_temporal_component(self):
        row = sample([100.], 30., 40.)
        terms = compose_reward(row, CONFIG)
        self.assertAlmostEqual(terms['reward_temporal'], -12.)
        self.assertAlmostEqual(row['reward_leading_silence'] + row['reward_trailing_silence'], -12.)
        self.assertEqual(row['reward_internal_pause'], 0.)
        self.assertAlmostEqual(sum(terms.values()), -17.)

    def test_vad_miss_with_correct_asr_keeps_protection(self):
        row = sample([], 20., 20.); row['activity']['no_speech'] = True
        self.assertEqual(pause_cost(row, CONFIG), 0.)

    def test_older_segment_records_keep_gap_statistics(self):
        row = sample([]); del row['activity']['internal_gaps_seconds']
        row['activity']['segments'] = [dict(start=0,end=1),dict(start=2,end=3),dict(start=4,end=5)]
        self.assertEqual(pause_cost(row, CONFIG), 0.)
        self.assertEqual(row['internal_pause_count'], 2)
        self.assertEqual(row['internal_pause_seconds'], 2.)

if __name__ == '__main__':
    unittest.main()
