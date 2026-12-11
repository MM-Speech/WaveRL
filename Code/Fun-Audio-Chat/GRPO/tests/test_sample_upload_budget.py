"""Verify complete comparison groups and actual audio object count."""

import unittest
from unittest.mock import patch
from fac_grpo.utils.telemetry import select_sample_groups, summarize


def records():
    return [dict(
        rank=rank, microstep=micro, candidate=candidate,
        instruction_text=f'Question {micro}:{rank}',
        instruction_wav_path=f'/input-{micro}-{rank}.wav',
        wav_path=f'/output-{micro}-{rank}-{candidate}.wav',
        text=f'Answer {candidate}', c_x='Happy',
        reward=float(candidate), reward_teacher=float(candidate),
        reward_wer=0., reward_dnsmos=0., reward_invalid=0.,
        advantage=0., truncated=False, valid=True, duration=2.,
    ) for micro in range(1, 5) for rank in range(6) for candidate in range(4)]


class SampleUploadTests(unittest.TestCase):
    def test_training_publishes_manifest_without_rendering_web_pages(self):
        import json
        import tempfile
        from pathlib import Path
        from fac_grpo.utils.artifacts import publish_samples
        with tempfile.TemporaryDirectory() as directory:
            path = publish_samples(directory, records(), 4)
            self.assertEqual(path.suffix, '.json')
            self.assertEqual(len(json.loads(path.read_text())), 8)
            self.assertFalse(list(Path(directory).rglob('*.html')))

    def test_two_complete_groups_with_all_four_candidates(self):
        selected = select_sample_groups(records(), step=4)
        self.assertEqual(len(selected), 8)
        keys = {(r['microstep'], r['rank']) for r in selected}
        self.assertEqual(len(keys), 2)
        for key in keys:
            self.assertEqual([r['candidate'] for r in selected
                              if (r['microstep'], r['rank']) == key], [0, 1, 2, 3])

    def test_selection_reproducible_and_independent_of_reward(self):
        rows = records()
        expected = [r['wav_path'] for r in select_sample_groups(rows, 8)]
        for r in rows:
            r['reward'] = -100 * r['reward']
        self.assertEqual([r['wav_path'] for r in select_sample_groups(rows, 8)], expected)

    def test_incomplete_groups_are_not_used(self):
        rows = records()[:3] + records()[4:8]
        selected = select_sample_groups(rows, 4)
        self.assertEqual(len(selected), 4)
        self.assertEqual({r['rank'] for r in selected}, {1})



if __name__ == '__main__':
    unittest.main()
