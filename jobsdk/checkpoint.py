"""Atomic checkpoints and cooperative SIGTERM handling for training scripts."""
import json
import os
import signal
from pathlib import Path

def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

class Checkpoint:
    """The training loop calls poll after each iteration and supplies save/load functions."""
    def __init__(self, root=None, job_id=None, rank=None):
        self.root = Path(root or os.environ.get("MLJOB_ROOT", "/checkpoints"))
        self.job_id = job_id or os.environ.get("MLJOB_ID", "local")
        self.rank = int(rank if rank is not None else os.environ.get("MLJOB_RANK", "0"))
        self.directory = self.root / self.job_id
        self.directory.mkdir(parents=True, exist_ok=True)
        self.stopping = False
        self.previous_handler = None

    def install(self):
        self.previous_handler = signal.signal(signal.SIGTERM, self._stop)
        return self

    def _stop(self, *_):
        self.stopping = True

    def save(self, iteration, save_state):
        # save_state writes a file at the supplied path.
        path = self.directory / f"rank-{self.rank}.checkpoint"
        temp = path.with_suffix(".tmp")
        save_state(str(temp))
        os.replace(temp, path)
        atomic_json(self.directory / f"rank-{self.rank}.json",
                    {"iteration": iteration, "checkpoint": str(path)})
        if self.rank == 0:
            atomic_json(self.directory / "progress.json", {"iteration": iteration})

    def resume(self, load_state):
        meta = self.directory / f"rank-{self.rank}.json"
        if not meta.exists():
            return 0
        data = json.loads(meta.read_text(encoding="utf-8"))
        load_state(data["checkpoint"])
        return data["iteration"]

    def poll(self, iteration, save_state):
        if self.stopping:
            self.save(iteration, save_state)
            return True
        return False

    def report_oom(self):
        generation = os.environ.get("MLJOB_GENERATION", "0")
        atomic_json(self.directory / f"oom-{generation}.json", {"rank": self.rank})
