"""A single data epoch, with optimizer steps distinct from rollout microsteps."""

import math


def epoch_plan(row_count, workers, grad_accum):
    if min(row_count, workers, grad_accum) < 1:
        raise ValueError("Dataset size, worker count, and grad_accum must be positive")
    # Keep the final partial rank batch, without padding or dropping examples.
    # The driver weights real prompts and all ranks still join gradient reduction.
    microsteps = math.ceil(row_count / workers)
    return microsteps, math.ceil(microsteps / grad_accum)


def microbatch_indices(row_count, workers, microstep):
    """Real row indices for ranks 0..N-1; remaining ranks have no rollout."""
    if min(row_count, workers) < 1 or microstep < 0:
        raise ValueError("Invalid microbatch coordinates")
    start = microstep * workers
    if start >= row_count:
        raise ValueError("Microstep is outside the dataset")
    return range(start, min(start + workers, row_count))


def step_prompt_count(row_count, workers, microsteps):
    return sum(len(microbatch_indices(row_count, workers, micro)) for micro in microsteps)


def step_microbatches(step, microsteps, grad_accum):
    return range((step - 1) * grad_accum, min(step * grad_accum, microsteps))


def checkpoint_plan(step, config):
    """Configured HF/full-state cadence; first/final saves protect boundaries."""
    if min(config["save_every"], config["state_save_every"], config["state_keep_last"]) < 1:
        raise ValueError("Checkpoint intervals and retention must be positive")
    boundary = step == config["max_steps"] or (step == 1 and config.get("save_first_step", True))
    state = boundary or step % config["state_save_every"] == 0
    hf = state or step % config["save_every"] == 0
    return hf, state
