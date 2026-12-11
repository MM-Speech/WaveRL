#!/usr/bin/env python3
"""Install WaveRL into the active Python environment and isolate reward dependencies."""

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import site
import subprocess
import sys
import sysconfig
import venv


RELEASE = Path(__file__).resolve().parents[2]


def runtime_directory(model_dir):
    return Path(os.environ.get(
        "WAVERL_RUNTIME", str(RELEASE / ".runtime" / model_dir.name)
    )).expanduser().resolve()


def requirements_digest(model_dir):
    digest = hashlib.sha256()
    files = [model_dir / "requirements.txt"]
    files += sorted((model_dir / "GRPO/requirements").glob("*.txt"))
    for path in files:
        digest.update(str(path.relative_to(model_dir)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def active_package_paths():
    paths = [sysconfig.get_path("purelib"), *site.getsitepackages()]
    return list(dict.fromkeys(str(Path(p).resolve()) for p in paths if p))


def check_versions(python, expected):
    program = (
        "import importlib.metadata as m, json, sys; "
        "expected=json.loads(sys.argv[1]); "
        "actual={key:m.version(key) for key in expected}; "
        "assert actual == expected, (actual, expected); print(json.dumps(actual))"
    )
    subprocess.run([str(python), "-c", program, json.dumps(expected)], check=True)


def check_components(model_dir, torch_versions):
    """Check actual imports and metadata using each component's own dependencies."""
    root = runtime_directory(model_dir)
    common = {"ray": "2.39.0", "numpy": "1.26.4", **torch_versions}
    for role, python, version in (
        ("student", sys.executable, "4.52.3"),
        ("reward", root / "reward/bin/python", "4.57.3"),
        ("text-judge", root / "text-judge/bin/python", "5.12.1"),
    ):
        check_versions(python, {**common, "transformers": version})
        subprocess.run([
            str(python), "-B", str(Path(__file__).with_name("check_dependencies.py")),
            "--model-dir", str(model_dir), "--role", role,
            "--cache-dir", str(root / "checks" / role),
        ], check=True)


def installation(model_dir):
    """Read a completed installation without importing any model libraries."""
    path = runtime_directory(model_dir) / "runtime.json"
    if not path.is_file():
        raise RuntimeError("Dependencies are not prepared. Run: bash setup.sh")
    config = json.loads(path.read_text())
    if config["python_prefix"] != str(Path(sys.prefix).resolve()):
        raise RuntimeError("Activate the Python environment used for bash setup.sh.")
    if config["requirements_digest"] != requirements_digest(model_dir):
        raise RuntimeError("Dependencies have changed. Run: bash setup.sh")
    for key in ("student_packages", "reward_packages", "text_judge_packages"):
        if not Path(config[key]).is_dir():
            raise RuntimeError(f"Missing installed dependencies: {key}. Run: bash setup.sh")
    return config


def verify_installation(model_dir):
    config = installation(model_dir)
    check_components(model_dir, config["torch_versions"])
    print("WaveRL dependencies are ready.")


def install(model_dir):
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use Python 3.12 for the recorded WaveRL dependencies.")
    try:
        torch_versions = {
            name: importlib.metadata.version(name) for name in ("torch", "torchaudio")
        }
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "Install matching PyTorch and torchaudio builds for your GPU first."
        ) from exc

    root = runtime_directory(model_dir)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = root / "runtime.json"
        if marker.exists():
            previous = json.loads(marker.read_text())
            if previous["python_prefix"] != str(Path(sys.prefix).resolve()):
                raise RuntimeError(
                    "This dependency directory belongs to another Python environment. "
                    "Set WAVERL_RUNTIME to a new directory."
                )
        marker.unlink(missing_ok=True)

        # Keep the user's GPU-enabled PyTorch build while installing dependencies.
        constraints = root / "torch-constraints.txt"
        constraints.write_text("".join(f"{k}=={v}\n" for k, v in torch_versions.items()))
        # Python 3.12 environments no longer include setuptools. Legacy audio
        # packages need the build tools before pip can prepare their metadata.
        build_tools = ["setuptools>=68,<82", "wheel"]
        build_options = []
        if model_dir.name == "Fun-Audio-Chat":
            # Build pyworld against the runtime NumPy headers. An unconstrained
            # isolated build can mix NumPy 2 generated code with NumPy 1 headers.
            build_tools += ["numpy==1.26.4", "Cython==3.0.12"]
            build_options = ["--no-build-isolation"]
        subprocess.run([
            sys.executable, "-m", "pip", "install", *build_tools,
        ], check=True)
        subprocess.run([
            sys.executable, "-m", "pip", "install", "-c", str(constraints),
            *build_options, "-r", str(model_dir / "requirements.txt"),
        ], check=True)

        shared_paths = active_package_paths()
        package_dirs = {}
        for name, requirements in (
            ("reward", ["reward.txt"]),
            ("text-judge", ["text-judge.txt"]),
        ):
            environment = root / name
            venv.EnvBuilder(with_pip=True, system_site_packages=False).create(environment)
            packages = environment / "lib/python3.12/site-packages"
            # Also support an active conda/virtual environment. Only dependency
            # files are written here; no model or dataset is copied.
            (packages / "waverl_shared.pth").write_text("\n".join(shared_paths) + "\n")
            command = [str(environment / "bin/python"), "-m", "pip", "install", "-c", str(constraints)]
            for filename in requirements:
                command += ["-r", str(model_dir / "GRPO/requirements" / filename)]
            subprocess.run(command, check=True)
            package_dirs[name] = str(packages)

        check_components(model_dir, torch_versions)
        config = {
            "python_prefix": str(Path(sys.prefix).resolve()),
            "python": sys.executable,
            "requirements_digest": requirements_digest(model_dir),
            "torch_versions": torch_versions,
            "student_packages": str(Path(sysconfig.get_path("purelib")).resolve()),
            "shared_packages": shared_paths,
            "reward_packages": package_dirs["reward"],
            "text_judge_packages": package_dirs["text-judge"],
        }
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(json.dumps(config, indent=2) + "\n")
        temporary.replace(marker)
    print("Setup complete. Configure paths.local.json, then run: bash train.sh")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Check the installation without installing packages")
    args = parser.parse_args()
    model_dir = args.model_dir.resolve()
    if args.check:
        verify_installation(model_dir)
    else:
        install(model_dir)


if __name__ == "__main__":
    main()
