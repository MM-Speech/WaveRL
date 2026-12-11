"""Synchronous GRPO with independent speech policy and reward workers."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import socket
import sys
import time

import numpy as np
import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from fac_grpo.training.actors import RewardWorker, StudentWorker, TextRewardWorker
from fac_grpo.audio.audio_metrics import AudioMetricWorker, submit_audio_metrics
from fac_grpo.training.objective import group_advantages
from fac_grpo.audio.pauses import validate_pause_config
from fac_grpo.utils.paths import RunPaths
from fac_grpo.runtime.runtime import worker_environment, text_judge_environment, validate_numpy_versions
from fac_grpo.rewards.conditions import STUDENT_PROMPT_POLICY
from fac_grpo.rewards.reward_model import validate_wer_config
from fac_grpo.rewards.text_reward import enabled as text_reward_enabled, validate_text_reward_config, apply_text_rewards


def load_rows(path):
    rows = []
    with open(path) as stream:
        for i, line in enumerate(stream):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ["instruction_text", "instruction_wav_path", "c_x"]:
                if key not in row:
                    raise ValueError(f"Data line {i+1} missing {key}")
            if not Path(row["instruction_wav_path"]).is_file():
                raise FileNotFoundError(row["instruction_wav_path"])
            row["id"] = str(row.get("id", i))
            rows.append(row)
    if not rows:
        raise ValueError("Empty dataset")
    return rows




def main():
    from fac_grpo.training.schedule import (checkpoint_plan, epoch_plan, step_microbatches,
                           microbatch_indices, step_prompt_count)
    from fac_grpo.utils.telemetry import summarize
    from fac_grpo.utils.artifacts import LocalRun, artifact_safely, publish_samples
    import hashlib

    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--run-name")
    p.add_argument("--output-dir")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--steps", type=int)
    p.add_argument("--workers", type=int)
    p.add_argument("--grad-accum", type=int)
    p.add_argument("--resume")
    p.add_argument("--allow-text-judge-recovery", action="store_true",
                   help="Allow only the 384-to-1024 token and neutral-score fallback recovery")
    p.add_argument("--allow-text-rubric-recovery", action="store_true",
                   help="Allow only the pinned v4-to-v5 fixed-content grading correction")
    args = p.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.allow_text_judge_recovery:
        if not args.resume:
            raise ValueError("Text-judge recovery requires a full training-state --resume")
        config["allow_text_judge_recovery"] = True
    if args.allow_text_rubric_recovery:
        if not args.resume or args.allow_text_judge_recovery:
            raise ValueError("Rubric correction requires a full-state resume and its own recovery flag")
        config["allow_text_rubric_recovery"] = True
    if config.get("student_prompt_policy") != STUDENT_PROMPT_POLICY:
        raise ValueError("This project requires the c_x-dependent student prompt policy")
    validate_text_reward_config(config)
    validate_wer_config(config)
    if text_reward_enabled(config):
        from fac_grpo.rewards.text_reward import RUBRIC, FORMAT_INSTRUCTION
        for key in ["model", "packages"]:
            if not Path(config["text_reward"][key]).is_dir():
                raise FileNotFoundError(f"Missing local text-judge {key}")
    for key in ["project", "fac_source", "tts_source", "asr_source", "vad_source",
                "student_model", "teacher_model", "asr_model", "dnsmos_model"]:
        if not Path(config[key]).exists():
            raise FileNotFoundError(f"Configured {key} is missing: {config[key]}")
    if args.smoke:
        config.update(
            student_workers=1,
            reward_workers=1,
            group_size=2,
            max_new_tokens=96,
            save_every=1,
            grad_accum=2,
            verify_hf_exports=True,
        )
    if args.workers:
        config["student_workers"] = args.workers
    if args.grad_accum:
        config["grad_accum"] = args.grad_accum
    if config["update_iterations"] != 1:
        raise ValueError("Streaming gradient accumulation requires update_iterations=1")
    checkpoint_plan(1, config)  # Validate retention/cadence before loading models.
    validate_pause_config(config)
    rows = load_rows(config["data"])
    random.Random(config["seed"]).shuffle(rows)
    microsteps, epoch_steps = epoch_plan(len(rows), config["student_workers"], config["grad_accum"])
    config["max_steps"] = min(args.steps or (2 if args.smoke else epoch_steps), epoch_steps)
    config["dataset_sha256"] = hashlib.sha256(Path(config["data"]).read_bytes()).hexdigest()
    config["epoch_steps"] = epoch_steps
    config["dataset_rows"] = len(rows)
    name = args.run_name or "fac-grpo-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    if "/" in name or name in [".", ".."]:
        raise ValueError("run-name must be a directory name")
    output = Path(
        args.output_dir
        or (str(Path(config["output_root"]) / name) if args.smoke else config["output_directory"])
    )
    if not output.resolve().is_relative_to(Path(config["workspace"]).resolve()):
        raise ValueError("Training output must remain in the configured workspace")
    start_step = 0
    if args.resume:
        config["resume_checkpoint"] = str(Path(args.resume).resolve())
        metadata = json.loads((Path(config["resume_checkpoint"]) / "metadata.json").read_text())
        start_step = metadata["step"]
        if metadata["dataset_sha256"] != config["dataset_sha256"]:
            raise ValueError("Resume dataset has changed")
        expected_cursor = min(start_step * config["grad_accum"], microsteps)
        if metadata["microstep_cursor"] != expected_cursor:
            raise ValueError("Resume accumulation schedule does not match saved data cursor")
    elif any((output / path).exists() for path in ["config/resolved_config.json", "resolved_config.json"]):
        raise FileExistsError(f"Existing run: {output}; use --resume to continue it")
    if start_step >= config["max_steps"]:
        raise ValueError("No remaining steps; checkpoint already reached requested limit")
    paths = RunPaths(output).ensure()
    import fcntl
    training_lock = (paths.logs / "training.lock").open("a")
    fcntl.flock(training_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.resume:
        from fac_grpo.checkpointing.resume import prepare_resume, validate_resume_state
        validation = validate_resume_state(config["resume_checkpoint"], config, metadata)
        recovery = prepare_resume(output, config["resume_checkpoint"], metadata)
        (paths.logs / "resume_validation.json").write_text(json.dumps(
            dict(validation=validation, recovery=recovery), indent=2))
    (paths.config / "resolved_config.json").write_text(json.dumps(config, indent=2))
    if text_reward_enabled(config):
        (paths.config / "text_reward_rubric.txt").write_text(RUBRIC + FORMAT_INSTRUCTION)
    print(
        f"RUN_DIRECTORY {output}; {len(rows)} rows; {microsteps} microsteps; "
        f"grad_accum={config['grad_accum']}; epoch_steps={epoch_steps}; start={start_step}",
        flush=True,
    )
    run = LocalRun(output, name, resume=bool(args.resume))
    run.summary.update(input_modality="audio", output_modalities=["text", "audio"],
                       reward_mode=config.get("reward_mode"), logging_backend="local",
                       student_prompt_policy=config["student_prompt_policy"],
                       text_reward_enabled=text_reward_enabled(config))
    print("LOCAL_MONITOR_DIRECTORY", paths.web, flush=True)
    address = os.environ.get("RAY_ADDRESS")
    if address:
        ray.init(address=address)
    else:
        ray.init(address="local", include_dashboard=False,
                 object_store_memory=1024 ** 3, num_gpus=__import__("torch").cuda.device_count())
    students, rewards, text_rewards, audio_workers = [], [], [], []
    try:
        nodes = sorted(
            [n for n in ray.nodes() if n["Alive"]], key=lambda n: n["NodeManagerAddress"]
        )
        required = config["student_workers"] + config["reward_workers"] * config.get("reward_gpus_per_worker", 1.0)
        if text_reward_enabled(config):
            required += 1
        if sum(n["Resources"].get("GPU", 0) for n in nodes) < required:
            raise RuntimeError("Not enough Ray GPU resources")
        audio_count = config.get('audio_metric_workers', 0)
        if not isinstance(audio_count, int) or isinstance(audio_count, bool) or audio_count < 0:
            raise ValueError('audio_metric_workers must be a nonnegative integer')
        cpu_required = config['student_workers'] + config['reward_workers'] + len(text_rewards) + audio_count
        if text_reward_enabled(config):
            cpu_required += 1
        if sum(n['Resources'].get('CPU', 0) for n in nodes) < cpu_required:
            raise RuntimeError('Not enough Ray CPU resources for audio scoring pool')
        for i in range(audio_count):
            node = nodes[i % len(nodes)]
            audio_workers.append(ray.remote(num_cpus=1, num_gpus=0, max_restarts=0)(AudioMetricWorker).options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(node['NodeID'], soft=False),
                runtime_env=worker_environment(config, student=False)).remote(config))
        for i in range(config["student_workers"]):
            node = nodes[i % len(nodes)]
            actor = (
                ray.remote(num_cpus=1, num_gpus=1, max_restarts=0)(StudentWorker)
                .options(
                    scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False),
                    runtime_env=worker_environment(config, student=True),
                )
                .remote(config, str(output), i)
            )
            students.append(actor)
            if config.get("train_backbone") and config.get("resume_checkpoint"):
                # Each constructor reads a full model/reference plus an Adam shard.
                # Avoid six simultaneous CPU deserializations on a 512-GiB node.
                # ready() only returns metadata; rollout/update stay parallel below.
                ray.get(actor.ready.remote(), timeout=1800)
                print(f"RESUME_STUDENT_READY rank={i} step={start_step}", flush=True)
        for i in range(config["reward_workers"]):
            node = nodes[(i + config["student_workers"]) % len(nodes)]
            actor = (
                ray.remote(num_cpus=1, num_gpus=config.get("reward_gpus_per_worker", 1.0), max_restarts=0)(RewardWorker)
                .options(
                    scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False),
                    runtime_env=worker_environment(config, student=False),
                )
                .remote(config, audio_workers=audio_workers)
            )
            rewards.append(actor)
        if text_reward_enabled(config):
            text_rewards.append(
                ray.remote(num_cpus=1, num_gpus=1, max_restarts=0)(TextRewardWorker)
                .options(
                    scheduling_strategy=NodeAffinitySchedulingStrategy(nodes[0]["NodeID"], soft=False),
                    runtime_env=text_judge_environment(config),
                ).remote(config)
            )
        ready = ray.get([a.ready.remote() for a in students + rewards + text_rewards + audio_workers], timeout=1800)
        validate_numpy_versions(np.__version__, ready)
        (paths.logs / "environment_versions.json").write_text(json.dumps(
            {"driver_numpy": np.__version__, "actor_numpy": [a["numpy_version"] for a in ready]}, indent=2))
        (paths.logs / "actors.json").write_text(json.dumps(ready, indent=2))
        print(
            "ACTORS_READY",
            json.dumps([{k: v for k, v in a.items() if k != "trainable_names"} for a in ready]),
            flush=True,
        )
        if len(students) > 1:
            address = ray.get(students[0].rendezvous.remote())
            collective = ray.get(
                [
                    s.init_distributed.remote(i, len(students), address)
                    for i, s in enumerate(students)
                ],
                timeout=180,
            )
            (paths.logs / "collective_check.json").write_text(json.dumps(collective, indent=2))
        rng_ready = ray.get([s.restore_pending_rng.remote() for s in students])
        (paths.logs / "rng_restored.json").write_text(json.dumps(rng_ready, indent=2))
        with (paths.logs / "metrics.jsonl").open("a") as stream:
            for step in range(start_step + 1, config["max_steps"] + 1):
                started = time.time()
                micros = list(step_microbatches(step, microsteps, config["grad_accum"]))
                update_prompts = step_prompt_count(len(rows), len(students), micros)
                # update() averages gradients across every student rank. This
                # scale makes each real prompt contribute 1/update_prompts.
                prompt_weight = len(students) / update_prompts
                records, updates = [], []
                phase_seconds = dict(rollout=0.0, reward=0.0, text_reward=0.0, update=0.0)
                for position, micro in enumerate(micros):
                    micro_started = time.time()
                    run.set_status("running", optimizer_step=step - 1, microstep=micro + 1, phase="生成候选语音")
                    print(f"ROLLOUT_BEGIN microstep={micro+1} optimizer_step={step}", flush=True)
                    per_rank = ray.get(
                        [
                            students[rank].rollout.remote(rows[index], micro + 1)
                            for rank, index in enumerate(microbatch_indices(len(rows), len(students), micro))
                        ],
                        timeout=1800,
                    )
                    phase_seconds["rollout"] += time.time() - micro_started
                    if step == start_step + 1 and position == 0:
                        checks = ray.get([s.replay_check.remote() for s in students[:len(per_rank)]], timeout=180)
                        (paths.logs / "replay_checks.json").write_text(json.dumps(checks, indent=2))
                        print("REPLAY_CHECK_PASSED", json.dumps(checks), flush=True)
                    flat = [item for group in per_rank for item in group]
                    print(f"ROLLOUT_READY microstep={micro+1} candidates={len(flat)} "
                          f"seconds={time.time()-micro_started:.1f}", flush=True)
                    chunks = [flat[i :: len(rewards)] for i in range(len(rewards))]
                    speculative = None
                    if text_rewards and config.get('overlap_text_reward', False):
                        # This order exactly matches the old acoustic-chunk join.
                        speculative = text_rewards[0].begin_speculative.remote([r for chunk in chunks for r in chunk])
                    run.set_status("running", optimizer_step=step - 1, microstep=micro + 1, phase="教师 / ASR / DNSMOS 评分")
                    phase_started = time.time()
                    audio_futures = (submit_audio_metrics(flat,audio_workers,config['group_size'],
                                     config.get('dnsmos_window_chunk_size',0)) if audio_workers else [None]*len(flat))
                    scored = ray.get(
                        [a.score_many.remote(chunk,audio_futures=audio_futures[i::len(rewards)])
                         for i,(a,chunk) in enumerate(zip(rewards,chunks))],
                        timeout=1800,
                    )
                    phase_seconds["reward"] += time.time() - phase_started
                    all_scored = [r for chunk in scored for r in chunk]
                    if text_rewards:
                        run.set_status("running", optimizer_step=step - 1, microstep=micro + 1,
                                       phase="文本内容评分 Qwen3.8-27B")
                        tick = time.time()
                        if speculative is not None:
                            ray.get(speculative, timeout=1800)
                            text_result = ray.get(text_rewards[0].finish_speculative.remote(all_scored), timeout=1800)
                            judgments = text_result['judgments']
                            phase_seconds['text_reward_compute'] = phase_seconds.get('text_reward_compute', 0.) + text_result['compute_seconds']
                        else:
                            judgments = ray.get(text_rewards[0].score_many.remote(all_scored), timeout=1800)
                        all_scored = apply_text_rewards(all_scored, judgments, config)
                        phase_seconds["text_reward"] += time.time() - tick
                    lookup = {(r["rank"], r["candidate"]): r for r in all_scored}
                    groups = [
                        [lookup[(r["rank"], r["candidate"])] for r in group] for group in per_rank
                    ]
                    advantages = [
                        group_advantages([r["reward"] for r in group]) for group in groups
                    ]
                    if all(np.std([r["reward"] for r in group]) < 1e-10 for group in groups):
                        raise RuntimeError(
                            "All groups have identical rewards; no relative training signal"
                        )
                    records.extend(
                        dict(r, advantage=a, microstep=micro + 1, optimizer_step=step)
                        for group, advs in zip(groups, advantages)
                        for r, a in zip(group, advs)
                    )
                    # Preserve already-scored samples even if a later accumulation microstep fails.
                    with (paths.logs / "scored_microsteps.jsonl").open("a") as scored_stream:
                        for r in records[-len(flat):]:
                            scored_stream.write(json.dumps(r, ensure_ascii=False) + "\n")
                    print(f"SCORED microstep={micro+1} "
                          f"reward_mean={np.mean([r['reward'] for r in records[-len(flat):]]):.6f}", flush=True)
                    phase_started = time.time()
                    batch_updates = ray.get(
                        [
                            s.update.remote(
                                advantages[rank] if rank < len(advantages) else None,
                                len(micros), position == 0, position == len(micros) - 1,
                                prompt_weight=prompt_weight,
                            )
                            for rank, s in enumerate(students)
                        ],
                        timeout=1200,
                    )
                    phase_seconds["update"] += time.time() - phase_started
                    updates.extend(batch_updates)
                    print(
                        f"MICROSTEP {micro+1}/{microsteps} optimizer_step={step} "
                        f"accumulation={position+1}/{len(micros)}",
                        flush=True,
                    )
                with (paths.logs / "rewards" / f"step-{step:05d}.json").open("w") as f:
                    json.dump(records, f, indent=2, ensure_ascii=False)
                cursor = micros[-1] + 1
                consumed = min(cursor * len(students), len(rows))
                metric = summarize(
                    records,
                    updates,
                    step,
                    time.time() - started,
                    consumed,
                    len(rows),
                    len(micros),
                )
                metric.update({"time/" + k + "_seconds": v for k, v in phase_seconds.items()})
                metric["progress/prompts_this_update"] = update_prompts
                # Persist the resumable state BEFORE any display/monitor operation.
                save_hf, save_state = checkpoint_plan(step, config)
                if step == 1 or save_state:
                    audits = ray.get([s.freeze_audit.remote() for s in students], timeout=120)
                    keys = ['head_fingerprint'] + (['backbone_fingerprint'] if config.get('train_backbone') else [])
                    if any(len({a[key] for a in audits}) != 1 for key in keys):
                        raise RuntimeError('Student replicas diverged before checkpoint publication')
                    (paths.logs / 'audits' / f'update-{step:05d}.json').write_text(json.dumps(audits, indent=2))
                if save_hf:
                    rng_states = ray.get([s.rng_state.remote() for s in students]) if save_state else []
                    trainer_state = {
                        "microstep_cursor": cursor, "prompts_seen": consumed,
                        "dataset_sha256": config["dataset_sha256"], "epoch_steps": epoch_steps,
                        "grad_accum": config["grad_accum"], "world_size": len(students),
                        "run_id": run.id,
                    }
                    if save_state and config.get('train_backbone'):
                        ray.get(students[0].prepare_checkpoint.remote(step), timeout=60)
                        ray.get([s.save_optimizer_shard.remote(step) for s in students], timeout=1200)
                    saved = ray.get(students[0].save.remote(
                        step, rng_states, trainer_state, save_state=save_state), timeout=1200)
                    print("CHECKPOINT", json.dumps(saved), flush=True)
                stream.write(json.dumps(metric) + "\n")
                stream.flush()
                artifact_safely(output, "metrics", lambda: run.log(metric, step=step))
                if step % config["sample_every"] == 0:
                    artifact_safely(output, "samples", lambda: publish_samples(
                        output, records, step, group_count=config.get("sample_groups", 2),
                        group_size=config["group_size"], seed=config["seed"],
                    ))
                print("STEP", json.dumps(metric), flush=True)
        audits = ray.get([s.freeze_audit.remote() for s in students])
        if len({a["head_fingerprint"] for a in audits}) != 1:
            raise RuntimeError("Student replicas diverged")
        if config.get('train_backbone') and len({a['backbone_fingerprint'] for a in audits}) != 1:
            raise RuntimeError('Student backbone replicas diverged')
        (paths.logs / "final_freeze_audit.json").write_text(json.dumps(audits, indent=2))
        (paths.logs / "SUCCESS").write_text("Training completed successfully\n")
        run.set_status("completed", optimizer_step=config["max_steps"])
    except BaseException as exc:
        import traceback
        run.set_status("failed", error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        for actor in students + rewards + text_rewards + audio_workers:
            ray.kill(actor)
        run.finish()
        ray.shutdown()


if __name__ == "__main__":
    main()
