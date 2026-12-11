import unittest
from step_grpo.training.schedule import epoch_plan, microbatch_indices, step_microbatches, step_prompt_count
from step_grpo.checkpointing.resume import validate_resume_config

class PartialBatchTests(unittest.TestCase):
    def test_actual_dataset_is_covered_once_with_six_students(self):
        microsteps, steps = epoch_plan(20523, 6, 4)
        self.assertEqual((microsteps, steps), (3421, 856))
        seen = [i for step in range(1, steps + 1)
                for micro in step_microbatches(step, microsteps, 4)
                for i in microbatch_indices(20523, 6, micro)]
        self.assertEqual(seen, list(range(20523)))
        tail = step_microbatches(steps, microsteps, 4)
        self.assertEqual(step_prompt_count(20523, 6, tail), 3)
        self.assertEqual(min(microsteps * 6, 20523), 20523)

    def test_resume_rejects_changed_tail_normalization(self):
        with self.assertRaises(ValueError):
            validate_resume_config({'batch_normalization_version': 'global_prompt_mean_v1'}, {})

