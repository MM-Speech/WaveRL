import unittest
import numpy as np
from step_grpo.rewards.teacher_mask import quiet_frame_weights, aggregate_teacher_logps


class TeacherMaskTests(unittest.TestCase):
    def test_predictable_quiet_does_not_raise_active_mean(self):
        speech = np.full((16, 40), -4.0)
        with_quiet = np.concatenate([speech, np.full((16, 10), -0.5)], axis=1)
        weights = np.r_[np.ones(40), np.zeros(10)]
        self.assertGreater(with_quiet.mean(), speech.mean())
        self.assertEqual(aggregate_teacher_logps(with_quiet, weights), -4.0)

    def test_silence_only_has_no_valid_reward(self):
        self.assertIsNone(aggregate_teacher_logps(np.full((16, 10), -0.1), np.zeros(10)))

    def test_quiet_tail_detected_but_low_level_vocal_sound_retained(self):
        sr = 16000
        tone = .1 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
        # A low-level voiced segment (-34 dB relative amplitude) stays above -42 dB.
        wav = np.r_[tone, tone * .02, np.zeros(sr)]
        m = quiet_frame_weights(wav, sr, 38)
        self.assertTrue(all(i['start'] > 1.9 for i in m['intervals']))
        self.assertLess(m['soft'][-5:].mean(), .01)
        self.assertGreater(m['soft'][13:23].mean(), .99)

    def test_waveform_is_not_modified(self):
        wav = np.r_[np.ones(16000) * .1, np.zeros(16000)].astype(np.float32)
        original = wav.copy()
        quiet_frame_weights(wav, 16000, 25)
        np.testing.assert_array_equal(wav, original)


if __name__ == '__main__':
    unittest.main()
