"""Checkpoints for training runs that span several cluster jobs (scripts/scitas/chain.sh).

    ckpt = Checkpoints(f"checkpoints/run-{os.environ.get('SLURM_ARRAY_TASK_ID', 0)}")  # one folder per run
    state = ckpt.load() or fresh_start()          # None on the very first job: start fresh
    if state["done"]: sys.exit()                  # the chain's leftover jobs end straight away
    ...in the training loop:
        if ckpt.due(): ckpt.save(state)           # every few minutes, overwrites latest.pkl: for resuming
        if step % 10_000 == 0: ckpt.save(state, keep=step)   # milestone, kept as step-000010000.pkl

state: anything pickle can store. Put in everything needed to continue exactly: model and optimizer (for PyTorch,
model.state_dict() and optimizer.state_dict()), step, random states (random.getstate(), np.random.get_state(),
torch.get_rng_state()), and for the simulator its clock sim.t and the links asleep. Only load checkpoints you
wrote yourself: loading a pickle can run code.
"""
import os
import pickle
import shutil
import time
from pathlib import Path


class Checkpoints:
    def __init__(self, folder, every=300):
        """folder: this run's checkpoints. every: seconds between frequent saves (see due())."""
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.latest = self.folder / "latest.pkl"
        self.every = every
        self.saved_at = time.monotonic()

    def load(self):
        """The last saved state, or None if this run has not saved yet."""
        if not self.latest.exists():
            return None
        with open(self.latest, "rb") as f:
            return pickle.load(f)

    def due(self):
        """True when `every` seconds have passed since the last save (or since the start)."""
        return time.monotonic() - self.saved_at >= self.every

    def save(self, state, keep=None):
        """Overwrite latest.pkl with state; with keep=<step>, also keep a copy as step-<step>.pkl."""
        _write(self.latest, lambda f: pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL))
        if keep is not None:
            with open(self.latest, "rb") as src:
                _write(self.folder / f"step-{keep:09d}.pkl", lambda f: shutil.copyfileobj(src, f))
        self.saved_at = time.monotonic()


def _write(path, write):
    """All or nothing: a job cut off mid-save leaves the previous file whole."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())  # on disk before the swap, so a crashed node cannot leave an empty file
    os.replace(tmp, path)
