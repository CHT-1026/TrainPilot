"""Private JSON checkpoints with atomic replace and an OS-released single-writer lock."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import tempfile

from .schema import RunState


class FileCheckpoints:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, run_id):
        if not re.fullmatch(r"[a-f0-9]{32}", run_id):
            raise ValueError("invalid_run_id")
        return self.root / (run_id + ".json")

    @contextmanager
    def lock(self, run_id):
        path = self.path(run_id).with_suffix(".lock")
        with path.open("a+b") as stream:
            if os.name == "nt":
                import msvcrt
                if stream.tell() == 0:
                    stream.write(b"0"); stream.flush()
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                if os.name == "nt":
                    stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def load(self, run_id, owner_id):
        path = self.path(run_id)
        if path.stat().st_size > 8 * 1024**2:
            raise ValueError("checkpoint_too_large")
        state = RunState.model_validate_json(path.read_text(encoding="utf-8"))
        if state.run_id != run_id or state.owner_id != owner_id:
            raise PermissionError("checkpoint_owner_mismatch")
        return state

    def save(self, state):
        path = self.path(state.run_id)
        content = json.dumps(state.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
        if len(content.encode()) > 8 * 1024**2:
            raise ValueError("checkpoint_too_large")
        fd, name = tempfile.mkstemp(prefix=state.run_id + ".", suffix=".tmp", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(content); stream.flush(); os.fsync(stream.fileno())
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)
