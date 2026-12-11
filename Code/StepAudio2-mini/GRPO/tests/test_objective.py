import unittest
import numpy as np
import torch
from step_grpo.audio.metrics import word_error_rate, text_units, DNSMOS
from step_grpo.training.objective import group_advantages, clipped_objective


class ObjectiveTests(unittest.TestCase):
    def test_group_rewards_have_relative_sign_and_population_scale(self):
        np.testing.assert_allclose(
            group_advantages([1, 0, 0, 0], epsilon=0),
            [np.sqrt(3), -1 / np.sqrt(3), -1 / np.sqrt(3), -1 / np.sqrt(3)],
        )
        self.assertEqual(group_advantages([-4, -4, -4]), [0, 0, 0])

    def test_positive_and_negative_advantage_have_opposite_gradients(self):
        for advantage, expected_sign in [(1, -1), (-1, 1)]:
            lp = torch.tensor([-1.0], requires_grad=True)
            loss, _ = clipped_objective(
                lp, lp.detach().clone(), lp.detach().clone(), advantage, 0.2, 0
            )
            loss.backward()
            self.assertEqual(int(torch.sign(lp.grad).item()), expected_sign)

    def test_clipping_stops_incentive_past_the_bound(self):
        for ratio, adv in [(1.5, 1), (0.5, -1)]:
            lp = torch.tensor([float(np.log(ratio))], requires_grad=True)
            loss, _ = clipped_objective(lp, torch.zeros(1), lp.detach().clone(), adv, 0.2, 0)
            loss.backward()
            self.assertAlmostEqual(lp.grad.item(), 0.0)

    def test_nonfinite_rewards_are_errors(self):
        with self.assertRaises(ValueError):
            group_advantages([0, float("nan")])

    def test_wer_uses_fac_text_and_handles_insertions(self):
        self.assertEqual(word_error_rate("Hello, WORLD!", "hello world"), 0)
        self.assertEqual(word_error_rate("one two", "one"), 0.5)
        self.assertEqual(word_error_rate("one", "one two three"), 2)
        self.assertEqual(word_error_rate("你好", "你号"), 0.5)
        self.assertEqual(word_error_rate("", ""), 0)
        self.assertEqual(text_units("Hello你好"), ["hello", "你", "好"])

    def test_empty_dnsmos_audio_is_rejected_before_tiling(self):
        with self.assertRaises(ValueError):
            DNSMOS.__new__(DNSMOS).score(np.empty(0, dtype=np.float32), 16000)


if __name__ == "__main__":
    unittest.main()
