"""Canonical on-disk layout for one local training run."""

from pathlib import Path


class RunPaths:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.config = self.root / "config"
        self.logs = self.root / "logs"
        self.audio = self.root / "audio"
        self.web = self.root / "web"
        self.hf = self.root / "checkpoints" / "hf"
        self.state = self.root / "checkpoints" / "state"
        self.provenance = self.root / "provenance"
        self.history = self.root / "history"

    def ensure(self):
        for folder in [
            self.config,
            self.logs,
            self.logs / "rewards",
            self.logs / "audits",
            self.audio,
            self.web / "samples",
            self.hf,
            self.state,
            self.provenance,
            self.history,
        ]:
            folder.mkdir(parents=True, exist_ok=True)
        return self
