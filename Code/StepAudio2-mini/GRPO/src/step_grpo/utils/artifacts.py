"""Training artifact files only; no HTML, server, external SDK or network dependency."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import traceback
import uuid
from step_grpo.utils.paths import RunPaths


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(temporary, path)


class LocalRun:
    def __init__(self, output, name, resume=False):
        self.output = RunPaths(output).ensure().logs
        self.name = name
        id_path = self.output / 'run_id.txt'
        self.id = id_path.read_text().strip() if resume and id_path.exists() else uuid.uuid4().hex[:12]
        id_path.write_text(self.id + '\n')
        self.summary = {}
        self.set_status('starting')

    def set_status(self, state, **details):
        status = dict(run_id=self.id, name=self.name, state=state,
                      updated_at=datetime.now(timezone.utc).isoformat(), **details)
        atomic_json(self.output / 'status.json', status)

    def log(self, metrics, step):
        atomic_json(self.output / 'latest_metrics.json', metrics)
        self.set_status('running', optimizer_step=step)

    def finish(self):
        atomic_json(self.output / 'run_summary.json', self.summary)


def artifact_safely(output, label, operation):
    """A display failure must never discard already-computed optimizer updates."""
    try:
        return operation()
    except Exception as exc:
        error = dict(component=label, error=type(exc).__name__, message=str(exc),
                     traceback=traceback.format_exc(), time=datetime.now(timezone.utc).isoformat())
        with (RunPaths(output).ensure().logs / 'monitor_errors.jsonl').open('a') as stream:
            stream.write(json.dumps(error, ensure_ascii=False) + '\n')
        print('MONITOR_WARNING', label, type(exc).__name__, str(exc), flush=True)
        return None



def publish_samples(output, records, step, group_count=2, group_size=4, seed=42):
    """Publish only a JSON manifest; the separate monitor owns HTML rendering."""
    from step_grpo.utils.telemetry import select_sample_groups
    selected = select_sample_groups(records, step, group_count, group_size, seed)
    directory = Path(output) / 'web' / 'samples'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'step-{step:05d}.json'
    atomic_json(path, selected)
    atomic_json(Path(output) / 'web' / 'latest_samples.json',
                dict(step=step, rows=len(selected), groups=group_count, file=path.name))
    return path
