"""Test launch and installation plumbing without GPUs, pip installs or model loading."""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


CODE = Path(__file__).resolve().parents[2]
SCRIPTS = CODE / "scripts"
sys.path.insert(0, str(SCRIPTS))
import setup
import launch


class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="waverl launch test ")
        self.root = Path(self.temporary.name)
        self.environment = patch.dict(os.environ, {"WAVERL_RUNTIME": str(self.root / "runtime")})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.addCleanup(self.temporary.cleanup)

    def resources(self, name):
        model = CODE / name
        runtime = setup.runtime_directory(model)
        runtime.mkdir(parents=True, exist_ok=True)
        for child in ("main", "reward", "judge"):
            (runtime / child).mkdir(exist_ok=True)
        metadata = {
            "python_prefix": str(Path(sys.prefix).resolve()),
            "requirements_digest": setup.requirements_digest(model),
            "student_packages": str(runtime / "main"),
            "reward_packages": str(runtime / "reward"),
            "text_judge_packages": str(runtime / "judge"),
            "shared_packages": [str(runtime / "main")],
        }
        (runtime / "runtime.json").write_text(json.dumps(metadata))
        paths = json.loads((model / "GRPO/configs/paths.example.json").read_text())
        for key in ("student_model", "teacher_model", "asr_model", "text_judge_model", "vocoder_model"):
            if key in paths:
                directory = self.root / key
                directory.mkdir(exist_ok=True)
                paths[key] = str(directory)
        data = self.root / "data.jsonl"
        data.write_text('{"id":"test","instruction_text":"test","instruction_wav_path":"/data/input.wav","c_x":null}\n')
        paths["data"] = str(data)
        paths_file = self.root / "local paths.json"
        paths_file.write_text(json.dumps(paths))
        return model, paths_file

    def test_actual_bash_dry_run_preserves_settings_for_both_models(self):
        for name, steps in (("Fun-Audio-Chat", 250), ("StepAudio2-mini", 150)):
            with self.subTest(model=name):
                model, paths = self.resources(name)
                output = self.root / name / "output with spaces"
                result = subprocess.run(
                    ["bash", str(model / "train.sh"), "--paths", str(paths),
                     "--output-dir", str(output), "--dry-run"],
                    cwd=self.root, env={**os.environ, "PYTHON": sys.executable},
                    text=True, capture_output=True, check=True,
                )
                resolved = json.loads(result.stdout)
                self.assertEqual(resolved["steps"], steps)
                self.assertFalse(output.exists())
                source = json.loads((model / "GRPO/configs/train.json").read_text())
                for key in ("learning_rate", "group_size", "student_workers", "reward_workers",
                            "grad_accum", "max_new_tokens", "kl_beta", "clip_epsilon", "smcl",
                            "backbone_dtype", "input_audio_dtype", "training_scope", "optimizer_type"):
                    self.assertEqual(resolved["config"][key], source[key], key)
                self.assertEqual(resolved["config"]["output_directory"], str(output))
                self.assertEqual(resolved["config"]["runtime_paths"]["driver"], [])

    def test_training_exec_uses_current_python_and_forwards_options(self):
        model, paths = self.resources("Fun-Audio-Chat")
        output = self.root / "output"
        with patch.object(launch.os, "execv") as execute:
            launch.train(model, ["--paths", str(paths), "--output-dir", str(output),
                                 "--steps", "7", "--workers", "3", "--grad-accum", "2"])
        executable, args = execute.call_args.args
        self.assertEqual(executable, sys.executable)
        self.assertEqual(args[:2], [sys.executable, str(model / "waverl-train.py")])
        for key, expected in (("--steps", "7"), ("--workers", "3"), ("--grad-accum", "2")):
            self.assertEqual(args[args.index(key) + 1], expected)
        config_path = Path(args[args.index("--config") + 1])
        self.assertTrue(config_path.is_file())
        self.assertTrue(config_path.is_relative_to(output))

    def test_smoke_retains_two_update_default_and_accepts_explicit_steps(self):
        model, paths = self.resources("StepAudio2-mini")
        for extra, expected in (([], 2), (["--steps", "1"], 1)):
            with contextlib.redirect_stdout(io.StringIO()) as text:
                launch.train(model, ["--paths", str(paths), "--output-dir", str(self.root / "output"),
                                     "--smoke", "--dry-run", *extra])
            self.assertEqual(json.loads(text.getvalue())["steps"], expected)

    def test_smoke_output_path_is_forwarded_independently_of_run_name(self):
        for name in ("Fun-Audio-Chat", "StepAudio2-mini"):
            model, paths = self.resources(name)
            output = self.root / name / "requested-output"
            with patch.object(launch.os, "execv") as execute:
                launch.train(model, ["--paths", str(paths), "--output-dir", str(output),
                                     "--smoke", "--run-name", "different-display-name"])
            command = execute.call_args.args[1]
            self.assertEqual(command[command.index("--output-dir") + 1], str(output))

    def test_existing_run_is_protected_and_resume_uses_full_state(self):
        model, paths = self.resources("StepAudio2-mini")
        output = self.root / "output"
        (output / "config").mkdir(parents=True)
        saved = output / "config/resolved_config.json"
        saved.write_text('{"original":true}')
        argv = ["--paths", str(paths), "--output-dir", str(output)]
        with self.assertRaises(FileExistsError):
            launch.train(model, argv)
        self.assertFalse((output / "launch").exists())
        checkpoint = output / "checkpoints/state/checkpoint-00010"
        checkpoint.mkdir(parents=True)
        (checkpoint / "metadata.json").write_text('{"step":10}')
        with patch.object(launch.os, "execv") as execute:
            launch.train(model, [*argv, "--resume", str(checkpoint)])
        args = execute.call_args.args[1]
        self.assertEqual(args[args.index("--resume") + 1], str(checkpoint))
        self.assertEqual(saved.read_text(), '{"original":true}')

    def test_missing_setup_and_changed_python_fail_before_training(self):
        model, paths = self.resources("Fun-Audio-Chat")
        marker = setup.runtime_directory(model) / "runtime.json"
        marker.unlink()
        with self.assertRaisesRegex(RuntimeError, "bash setup.sh"):
            setup.installation(model)
        model, paths = self.resources("Fun-Audio-Chat")
        metadata = json.loads(marker.read_text())
        metadata["python_prefix"] = "/some/other/environment"
        marker.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(RuntimeError, "Activate"):
            setup.installation(model)

    def test_inference_forwards_audio_paths_without_changing_settings(self):
        for name in ("Fun-Audio-Chat", "StepAudio2-mini"):
            model = CODE / name
            arguments = ["--audio", "/data/question with spaces.wav", "--output-dir", "/tmp/answer"]
            with patch.object(launch.os, "execv") as execute:
                launch.infer(model, arguments)
            self.assertEqual(execute.call_args.args,
                             (sys.executable, [sys.executable, str(model / "waverl-infer.py"), *arguments]))

    def test_long_output_directory_does_not_become_ray_socket_directory(self):
        for name in ("Fun-Audio-Chat", "StepAudio2-mini"):
            path = CODE / name / "waverl-train.py"
            spec = importlib.util.spec_from_file_location("training_entry", path)
            entry = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(entry)
            runtime = self.root / ("long-output-directory-" * 8) / ".runtime"
            with patch.dict(os.environ), patch.object(sys, "path", list(sys.path)):
                os.environ.pop("RAY_TMPDIR", None)
                entry.prepare_runtime({"runtime_root": str(runtime)})
                scratch = Path(os.environ["RAY_TMPDIR"])
                self.assertEqual(scratch.parent, Path("/tmp"))
                self.assertLess(len(str(scratch)), 35)
                self.assertTrue((runtime / "driver/tmp").is_dir())

    def test_training_preserves_explicit_ray_scratch_override(self):
        for name in ("Fun-Audio-Chat", "StepAudio2-mini"):
            spec = importlib.util.spec_from_file_location("training_entry", CODE / name / "waverl-train.py")
            entry = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(entry)
            with patch.dict(os.environ, {"RAY_TMPDIR": "/tmp/custom-ray"}), \
                 patch.object(sys, "path", list(sys.path)):
                entry.prepare_runtime({"runtime_root": str(self.root / name)})
                self.assertEqual(os.environ["RAY_TMPDIR"], "/tmp/custom-ray")

    def test_setup_preserves_torch_build_and_only_isolates_reward_dependencies(self):
        model = CODE / "Fun-Audio-Chat"
        environments = []
        def create(path):
            environments.append(path.name)
            (path / "lib/python3.12/site-packages").mkdir(parents=True)
        with patch.object(setup.importlib.metadata, "version", return_value="2.11.0"), \
             patch.object(setup.venv.EnvBuilder, "create", side_effect=create), \
             patch.object(setup.subprocess, "run") as run, \
             contextlib.redirect_stdout(io.StringIO()):
            setup.install(model)
        self.assertEqual(environments, ["reward", "text-judge"])
        config = setup.installation(model)
        self.assertEqual(config["python"], sys.executable)
        self.assertEqual(config["torch_versions"], {"torch": "2.11.0", "torchaudio": "2.11.0"})
        pip_calls = [call.args[0] for call in run.call_args_list if "pip" in call.args[0]]
        self.assertEqual(len(pip_calls), 4)
        self.assertIn("setuptools>=68,<82", pip_calls[0])
        self.assertTrue(all("-c" in args for args in pip_calls[1:]))
        self.assertEqual(pip_calls[0][0], sys.executable)

    def test_interrupted_setup_does_not_publish_success(self):
        model = CODE / "StepAudio2-mini"
        with patch.object(setup.importlib.metadata, "version", return_value="2.11.0"), \
             patch.object(setup.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "pip")):
            with self.assertRaises(subprocess.CalledProcessError):
                setup.install(model)
        self.assertFalse((setup.runtime_directory(model) / "runtime.json").exists())


if __name__ == "__main__":
    unittest.main()
