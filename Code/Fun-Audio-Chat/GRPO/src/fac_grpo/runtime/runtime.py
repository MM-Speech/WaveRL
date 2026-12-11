"""Portable process isolation; no cloud addresses or platform launch commands."""
import os
from pathlib import Path

def _environment(config, role):
    root = Path(config["runtime_root"]) / role
    (root / "tmp").mkdir(parents=True, exist_ok=True)
    paths = [config["project"] + "/src"]
    extra = config.get("runtime_paths", {})
    if role == "student":
        paths += [config.get("fac_source", config.get("student_source")), config["student_packages"]]
    elif role == "reward":
        paths += [config["tts_source"], config["asr_source"]]
    elif role == "text_judge":
        paths += [config["text_reward"]["packages"]]
    paths += extra.get(role, []) + extra.get("common", [])
    env = dict(PYTHONPATH=os.pathsep.join(str(p) for p in paths if p),
        PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1", HF_HOME=str(root/"hf"), HF_MODULES_CACHE=str(root/"hf/modules"),
        MODELSCOPE_CACHE=str(root/"modelscope"), XDG_CACHE_HOME=str(root/"xdg"),
        TORCH_HOME=str(root/"torch"), MPLCONFIGDIR=str(root/"matplotlib"),
        NUMBA_CACHE_DIR=str(root/"numba"), TMPDIR=str(root/"tmp"))
    if config.get("vocoder_model"):
        env["WAVERL_COSYVOICE_MODEL"] = config["vocoder_model"]
    if config.get("speaker_embedding"):
        env["WAVERL_SPEAKER_EMBEDDING"] = config["speaker_embedding"]
    if role == "text_judge":
        env.update(MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    return {"env_vars": env}

def driver_environment(config):
    return _environment(config, "driver")

def worker_environment(config, student):
    return _environment(config, "student" if student else "reward")

def text_judge_environment(config):
    return _environment(config, "text_judge")

def validate_numpy_versions(driver_version, actors):
    mismatched = [a.get("numpy_version") for a in actors
                  if a.get("numpy_version") != driver_version]
    if mismatched:
        raise RuntimeError(f"NumPy version mismatch before training: driver={driver_version}, actors={mismatched}")
