"""Epoch coverage, actual gradient accumulation, HF reload, and RNG recovery."""

import copy
import json
from pathlib import Path
import random
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from fac_grpo.checkpointing.checkpoint import capture_rng, restore_rng, export_huggingface, publish_training_state
from fac_grpo.training.schedule import checkpoint_plan, epoch_plan, step_microbatches
from fac_grpo.checkpointing.resume import prepare_resume, validate_resume_state
from fac_grpo.policy.student import SpeechPolicy


class TrainingTests(unittest.TestCase):
    def test_epoch_coverage_including_partial_accumulation(self):
        microsteps, steps = epoch_plan(31044, 6, 4)
        self.assertEqual((microsteps, steps), (5174, 1294))
        micros = [m for s in range(1, steps + 1) for m in step_microbatches(s, microsteps, 4)]
        self.assertEqual(micros, list(range(5174)))
        self.assertEqual(len(step_microbatches(1294, microsteps, 4)), 2)

    def test_accumulation_equals_full_batch_update(self):
        def policy():
            p = SpeechPolicy.__new__(SpeechPolicy)
            p.head = nn.Module()
            p.head.lm_head = nn.Linear(1, 1, bias=False)
            p.head.lm_head.weight.data.fill_(0.2)
            p.reference = copy.deepcopy(p.head)
            p.optimizer = torch.optim.SGD(p.head.parameters(), lr=0.03)
            p.config = dict(clip_epsilon=0.2, kl_beta=0.001, max_grad_norm=100)
            p.distributed = False
            p.audit_freeze = lambda: None
            p.logprobs = lambda c, h=None: (h or p.head).lm_head.weight.flatten() * c["feature"]
            return p

        a, b = policy(), policy()
        candidates = [{"feature": f, "old_logp": torch.tensor([0.2 * f])} for f in [1, 2, 3, 5]]
        with patch("torch.cuda.max_memory_allocated", return_value=0):
            a.candidates = candidates
            a.update([1, -1, 1, -1])
            b.candidates = candidates[:2]
            b.update([1, -1], accumulation_steps=2, begin=True, finish=False)
            self.assertEqual(b.head.lm_head.weight.item(), torch.tensor(0.2).item())
            b.candidates = candidates[2:]
            b.update([1, -1], accumulation_steps=2, begin=False, finish=True)
        torch.testing.assert_close(a.head.lm_head.weight, b.head.lm_head.weight)

    def test_atomic_latest_and_rng_recovery(self):
        state = capture_rng()
        expected = (random.random(), np.random.rand(), torch.rand(3))
        restore_rng(state)
        actual = (random.random(), np.random.rand(), torch.rand(3))
        self.assertEqual(expected[:2], actual[:2])
        torch.testing.assert_close(expected[2], actual[2])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            for step in [1, 20, 40, 60, 80, 100]:
                publish_training_state(
                    directory, {"step": step, "rng_states": [state]}, {"step": step}
                )
            latest = Path(directory) / "checkpoint-latest"
            self.assertEqual(json.loads((latest / "metadata.json").read_text())["step"], 100)
            self.assertEqual(sorted(p.name for p in Path(directory).glob("checkpoint-*")
                                    if not p.is_symlink()),
                             ["checkpoint-00060", "checkpoint-00080", "checkpoint-00100"])
            saved = torch.load(latest / "training_state.pt", weights_only=False)
            restore_rng(saved["rng_states"][0])
            self.assertEqual(random.random(), expected[0])

    def test_hf_and_full_state_have_independent_schedules(self):
        cfg = dict(save_every=10, state_save_every=20, state_keep_last=3,
                   save_first_step=True, max_steps=1294)
        self.assertEqual(checkpoint_plan(10, cfg), (True, False))
        self.assertEqual(checkpoint_plan(20, cfg), (True, True))
        self.assertEqual(checkpoint_plan(30, cfg), (True, False))
        self.assertEqual(checkpoint_plan(1, cfg), (True, True))
        self.assertEqual(checkpoint_plan(1294, cfg), (True, True))
        self.assertEqual(checkpoint_plan(101, cfg), (False, False))

    def test_failed_publication_preserves_all_three_existing_states(self):
        with tempfile.TemporaryDirectory() as directory:
            for step in [60, 80, 100]:
                publish_training_state(directory, {"step": step}, {"step": step})
            with patch("torch.save", side_effect=OSError("injected write failure")):
                with self.assertRaises(OSError):
                    publish_training_state(directory, {"step": 120}, {"step": 120})
            self.assertEqual(json.loads((Path(directory)/"checkpoint-latest/metadata.json").read_text())["step"], 100)
            for step in [60, 80, 100]:
                self.assertTrue((Path(directory)/f"checkpoint-{step:05d}/training_state.pt").is_file())
            publish_training_state(directory, {"step": 120}, {"step": 120})
            self.assertFalse((Path(directory)/"checkpoint-00060").exists())
            self.assertFalse(list(Path(directory).glob("*.partial")))

    def test_each_retained_point_restores_adamw_lr_rng_and_data_position(self):
        """Real save/load through SpeechPolicy, followed by the same next update."""
        random.seed(17); np.random.seed(17); torch.manual_seed(17)
        head = nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=0)
        config = dict(student_model="test-base", student_workers=6, grad_accum=4,
                      learning_rate=.003, seed=42, data="test-data")
        data_order = list(range(1000))
        random.Random(config["seed"]).shuffle(data_order)
        expected = {}

        def update(model, opt, step):
            x = torch.randn(3, 2) * (1 + random.random() + data_order[(step-1)*4]/1000)
            y = torch.randn(3, 2) + float(np.random.rand())
            opt.zero_grad(); ((model(x) - y) ** 2).mean().backward(); opt.step()

        with tempfile.TemporaryDirectory() as directory:
            states = Path(directory)/"checkpoints/state"
            for step in range(1, 102):
                update(head, optimizer, step)
                if step in [61, 81, 101]:
                    expected[step-1] = (copy.deepcopy(head.state_dict()), copy.deepcopy(optimizer.state_dict()))
                if step % 20 == 0:
                    trainer = dict(microstep_cursor=step*4, prompts_seen=step*24,
                                   dataset_sha256="test-sha", grad_accum=4, world_size=6,
                                   run_id="test-run", epoch_steps=1294)
                    payload = dict(format_version=2, speech_head=head.state_dict(),
                                   optimizer=optimizer.state_dict(), step=step, config=config,
                                   base_model="test-base", hf_checkpoint="/not-needed-for-embedded-head",
                                   rng_states=[capture_rng() for _ in range(6)], trainer_state=trainer,
                                   lr_scheduler=None, lr_schedule="constant")
                    publish_training_state(states, payload, dict(trainer, step=step))
            for step in [60, 80, 100]:
                path = states/f"checkpoint-{step:05d}"
                metadata = json.loads((path/"metadata.json").read_text())
                validation = validate_resume_state(path, config, metadata)
                self.assertTrue(validation["embedded_speech_head"])
                self.assertEqual(metadata["microstep_cursor"], step*4)
                policy = SpeechPolicy.__new__(SpeechPolicy)
                policy.head = nn.Linear(2, 2)
                policy.optimizer = torch.optim.AdamW(policy.head.parameters(), lr=.9)
                policy.config = config; policy.output = Path(directory); policy.rank = 0
                policy.pending_rng = None
                self.assertEqual(policy.load_checkpoint(path), step)
                self.assertEqual(policy.optimizer.param_groups[0]["lr"], .003)
                policy.restore_pending_rng()
                next_step = metadata["microstep_cursor"] // config["grad_accum"] + 1
                self.assertEqual(list(step_microbatches(next_step, 1000, 4))[0], metadata["microstep_cursor"])
                update(policy.head, policy.optimizer, next_step)
                expected_head, expected_opt = expected[step]
                for key, tensor in policy.head.state_dict().items():
                    torch.testing.assert_close(tensor, expected_head[key], rtol=0, atol=0)
                actual_opt = policy.optimizer.state_dict()
                self.assertEqual(actual_opt["param_groups"], expected_opt["param_groups"])
                for key, values in actual_opt["state"].items():
                    for name, tensor in values.items():
                        torch.testing.assert_close(tensor, expected_opt["state"][key][name], rtol=0, atol=0)

    def test_rollback_archives_future_without_mixing_steps_or_destroying_selected_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rel in ["logs", "config", "audio", "web/samples", "web/data", "logs/rewards", "checkpoints/hf"]:
                (root/rel).mkdir(parents=True, exist_ok=True)
            for step in [60, 80, 100]:
                publish_training_state(root/"checkpoints/state", {"step": step},
                                       dict(step=step, microstep_cursor=step*4, run_id="same-run"))
                (root/"checkpoints/hf"/f"checkpoint-{step:05d}").mkdir()
                (root/"logs/rewards"/f"step-{step:05d}.json").write_text("[]")
                (root/"web/samples"/f"step-{step:05d}.json").write_text("[]")
                (root/"web/data"/f"step-{step:05d}.js").write_text("snapshot")
            (root/"web/index.html").write_text("future snapshot")
            (root/"web/data/state.js").write_text("future state")
            for micro in [240, 241, 400]:
                (root/"audio"/f"step-{micro:05d}").mkdir()
            (root/"logs/metrics.jsonl").write_text(''.join(json.dumps({"step": n})+'\n' for n in [60, 80, 100]))
            (root/"logs/scored_microsteps.jsonl").write_text(''.join(json.dumps({"microstep": n})+'\n' for n in [240,241,400]))
            chosen = root/"checkpoints/state/checkpoint-00060"
            result = prepare_resume(root, chosen, json.loads((chosen/"metadata.json").read_text()))
            self.assertTrue(chosen.is_dir())
            self.assertEqual((root/"checkpoints/state/checkpoint-latest").resolve(), chosen)
            self.assertFalse((root/"checkpoints/state/checkpoint-00080").exists())
            self.assertTrue((Path(result["archive"])/"checkpoints/state/checkpoint-00080/metadata.json").exists())
            self.assertFalse((Path(result["archive"])/"checkpoints/state/checkpoint-00080/training_state.pt").exists())
            self.assertEqual(json.loads((root/"logs/metrics.jsonl").read_text()), {"step":60})
            self.assertEqual(json.loads((root/"logs/scored_microsteps.jsonl").read_text()), {"microstep":240})
            self.assertTrue((root/"audio/step-00240").is_dir())
            self.assertFalse((root/"audio/step-00241").exists())
            self.assertTrue((root/"web/data/step-00060.js").exists())
            self.assertFalse((root/"web/data/step-00080.js").exists())
            self.assertTrue((Path(result["archive"])/"web/data/step-00080.js").exists())
            self.assertTrue((Path(result["archive"])/"web/index.html").exists())
            self.assertFalse((root/"web/data/state.js").exists())
            # The new branch can publish 80 again without overwriting the abandoned one.
            publish_training_state(root/"checkpoints/state", {"step":80}, {"step":80})

    def test_hf_only_save_does_not_publish_or_prune_training_states(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = SpeechPolicy.__new__(SpeechPolicy)
            policy.output = Path(directory)
            policy.head = nn.Linear(2, 2)
            policy.optimizer = torch.optim.AdamW(policy.head.parameters(), lr=.003)
            policy.config = dict(student_model="test-base", state_keep_last=3, student_workers=6)
            policy.audit_freeze = lambda: {"frozen_unchanged": True}
            for step in [20,40,60]:
                publish_training_state(policy.output/"checkpoints/state", {"step":step}, {"step":step})

            def fake_export(policy, path):
                path.mkdir(parents=True)
                return path

            with patch("fac_grpo.checkpointing.checkpoint.export_huggingface", side_effect=fake_export), \
                 patch("fac_grpo.checkpointing.checkpoint.publish_training_state") as publish:
                result = policy.save(70, [], {"microstep_cursor":280}, save_state=False)
            publish.assert_not_called()
            self.assertIsNone(result["training_state"])
            latest = json.loads((policy.output/"checkpoints/state/checkpoint-latest/metadata.json").read_text())
            self.assertEqual(latest["step"],60)

    def test_full_state_save_embeds_trained_head_without_requiring_hf_to_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = SpeechPolicy.__new__(SpeechPolicy)
            policy.output = Path(directory); policy.rank = 0; policy.pending_rng = None
            policy.head = nn.Linear(2,2)
            policy.optimizer = torch.optim.AdamW(policy.head.parameters(), lr=.003)
            policy.head(torch.ones(1,2)).sum().backward(); policy.optimizer.step()
            policy.config = dict(student_model="test-base", student_workers=6,
                                 state_keep_last=3, learning_rate=.003, grad_accum=4)
            policy.audit_freeze = lambda: {"frozen_unchanged":True}
            expected = copy.deepcopy(policy.head.state_dict())
            trainer = dict(microstep_cursor=320, prompts_seen=1920, dataset_sha256="test",
                           grad_accum=4, world_size=6, run_id="test")

            def fake_export(policy, path):
                path.mkdir(parents=True)
                return path

            with patch("fac_grpo.checkpointing.checkpoint.export_huggingface", side_effect=fake_export):
                saved = policy.save(80, [capture_rng() for _ in range(6)], trainer)
            path = Path(saved["training_state"])
            meta = json.loads((path/"metadata.json").read_text())
            self.assertEqual(validate_resume_state(path,policy.config,meta)["optimizer_entries"],2)
            import shutil
            shutil.rmtree(saved["hf_checkpoint"])
            with torch.no_grad():
                for parameter in policy.head.parameters():parameter.add_(100)
            self.assertEqual(policy.load_checkpoint(path),80)
            for key,value in policy.head.state_dict().items():
                torch.testing.assert_close(value,expected[key],rtol=0,atol=0)

    def test_hf_export_reloads_untied_fp32_head_exactly(self):
        from funaudiochat.configuration_funaudiochat import FunAudioChatConfig
        from funaudiochat.modeling_funaudiochat import FunAudioChatForConditionalGeneration
        from transformers import AutoModelForSeq2SeqLM

        tiny = dict(
            model_type="qwen3",
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=64,
            tie_word_embeddings=False,
        )
        config = FunAudioChatConfig(
            text_config=tiny.copy(),
            audio_config=dict(
                num_mel_bins=8,
                encoder_layers=1,
                encoder_attention_heads=2,
                encoder_ffn_dim=32,
                d_model=16,
                max_source_positions=32,
                n_window=4,
                output_dim=16,
                group_size=5,
                codebook_size=32,
                bos_token_id=29,
                eos_token_id=30,
                pad_token_id=31,
                crq_transformer_config=tiny.copy(),
            ),
        )
        model = FunAudioChatForConditionalGeneration(config).to(dtype=torch.bfloat16)
        head = model.audio_invert_tower
        head.lm_head.weight = nn.Parameter(head.lm_head.weight.detach().clone())
        head.float()
        with torch.no_grad():
            head.lm_head.weight.add_(1e-6)
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            base = Path(directory) / "base"
            base.mkdir()
            policy = types.SimpleNamespace(
                model=model,
                config={
                    "student_model": str(base),
                    "fac_source": str(project.parent / "native_model"),
                },
            )
            exported = export_huggingface(policy, Path(directory) / "checkpoint-00050")
            loaded = AutoModelForSeq2SeqLM.from_pretrained(
                exported, trust_remote_code=True, torch_dtype=torch.bfloat16
            )
            self.assertEqual(loaded.audio_invert_tower.lm_head.weight.dtype, torch.float32)
            with torch.no_grad():
                out = loaded.audio_invert_tower(
                    inputs_embeds=torch.randn(1, 2, 16).bfloat16(), return_dict=True
                )
            self.assertTrue(torch.isfinite(out.logits).all())
            self.assertNotEqual(
                loaded.audio_invert_tower.lm_head.weight.data_ptr(),
                loaded.audio_tower.embed_tokens.weight.data_ptr(),
            )
            for key, value in head.state_dict().items():
                torch.testing.assert_close(
                    value, loaded.audio_invert_tower.state_dict()[key], rtol=0, atol=0
                )
            torch.testing.assert_close(
                model.audio_tower.embed_tokens.weight,
                loaded.audio_tower.embed_tokens.weight,
                rtol=0,
                atol=0,
            )


if __name__ == "__main__":
    unittest.main()
