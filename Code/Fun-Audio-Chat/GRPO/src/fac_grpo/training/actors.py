"""Ray actors keep incompatible Transformers versions in separate processes."""

import os
from pathlib import Path


class StudentWorker:
    def __init__(self, config, output_dir, rank):
        import torch
        import transformers

        assert transformers.__version__ == "4.52.3", transformers.__version__
        torch.set_num_threads(1)
        torch.cuda.set_device(0)
        import random
        import numpy as np

        torch.manual_seed(config["seed"] + rank)
        random.seed(config["seed"] + rank)
        np.random.seed(config["seed"] + rank)
        os.chdir(config["fac_source"])
        if config.get('train_backbone'):
            from fac_grpo.policy.joint_student import JointSpeechPolicy as SpeechPolicy
        else:
            from fac_grpo.policy.student import SpeechPolicy

        self.policy = SpeechPolicy(config, output_dir, rank=rank)
        self.rank = rank
        self.output = Path(output_dir)
        (self.output / "logs/audits").mkdir(parents=True, exist_ok=True)
        import json

        (self.output / "logs/audits" / f"parameters-rank-{rank}.json").write_text(
            json.dumps(self.policy.report, indent=2)
        )

    def ready(self):
        import socket
        import torch
        import numpy as np

        return dict(
            self.policy.report,
            rank=self.rank,
            numpy_version=np.__version__,
            hostname=socket.gethostname(),
            device=torch.cuda.get_device_name(0),
            visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        )

    def rendezvous(self):
        import socket
        import ray

        with socket.socket() as sock:
            sock.bind(("0.0.0.0", 0))
            port = sock.getsockname()[1]
        return f"tcp://{ray.util.get_node_ip_address()}:{port}"

    def init_distributed(self, rank, world_size, address):
        return self.policy.init_distributed(rank, world_size, address)

    def rollout(self, row, step):
        return self.policy.rollout(row, step, self.rank, self.policy.config["group_size"])

    def replay_check(self):
        return self.policy.replay_check()

    def update(self, advantages, accumulation_steps=1, begin=True, finish=True, prompt_weight=None):
        return self.policy.update(advantages, accumulation_steps, begin, finish, prompt_weight=prompt_weight)

    def rng_state(self):
        return self.policy.rng_state()

    def restore_pending_rng(self):
        return self.policy.restore_pending_rng()

    def save(self, step, rng_states, trainer_state, save_state=True):
        return self.policy.save(step, rng_states, trainer_state, save_state=save_state)

    def prepare_checkpoint(self, step):
        return self.policy.prepare_checkpoint(step)

    def save_optimizer_shard(self, step):
        return self.policy.save_optimizer_shard(step)

    def freeze_audit(self):
        return self.policy.audit_freeze()


class RewardWorker:
    def __init__(self, config, audio_workers=None):
        import torch
        import transformers

        assert transformers.__version__.startswith("4.57."), transformers.__version__
        torch.set_num_threads(1)
        torch.cuda.set_device(0)
        from fac_grpo.rewards.rewards import RewardEvaluator

        self.evaluator = RewardEvaluator(config, audio_workers=audio_workers)

    def ready(self):
        import socket
        import torch
        import numpy as np

        return {
            "hostname": socket.gethostname(),
            "numpy_version": np.__version__,
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "teacher": "Qwen3-TTS",
            "speaker": "Vivian",
            "asr": "Qwen3-ASR",
            "asr_max_new_tokens": self.evaluator.asr.max_new_tokens,
            "dnsmos": "P.835",
            "device_total_gib": torch.cuda.get_device_properties(0).total_memory / 1024**3,
            "allocated_gib": torch.cuda.memory_allocated() / 1024**3,
        }

    def score_many(self, candidates, audio_futures=None):
        return self.evaluator.score_many(candidates, audio_futures=audio_futures)


class TextRewardWorker:
    """Own one GPU; never load the27B model into an acoustic reward actor."""
    def __init__(self, config):
        from fac_grpo.rewards.text_judge import QwenTextJudge
        self.judge = QwenTextJudge(config)

    def ready(self):
        import socket
        return dict(self.judge.runtime, actor_type="text_reward", hostname=socket.gethostname(),
                    visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))

    def score_many(self, candidates):
        return self.judge.score_many(candidates)

    def begin_speculative(self, candidates):
        return self.judge.begin_speculative(candidates)

    def finish_speculative(self, candidates):
        return self.judge.finish_speculative(candidates)
