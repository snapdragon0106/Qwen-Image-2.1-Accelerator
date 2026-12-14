"""Opt-in, per-user history for local ComfyUI. Never enqueue restored jobs."""

from functools import wraps
import json
import logging
import math
import os
from pathlib import Path
import sqlite3

LOG = logging.getLogger("qwen21")
SENSITIVE = {"auth_token_comfy_org", "api_key_comfy_org"}


def clean(key, row):
    """Keep only the public five fields of ComfyUI's completed job tuple."""
    prompt = row["prompt"]
    if not (
        isinstance(key, str)
        and isinstance(prompt, (list, tuple))
        and len(prompt) in (5, 6)
        and type(prompt[0]) in (float, int)
        and math.isfinite(prompt[0])
        and prompt[1] == key
        and isinstance(prompt[2], dict)
        and isinstance(prompt[3], dict)
        and isinstance(prompt[4], (tuple, list))
        and isinstance(row["outputs"], dict)
        and isinstance(row["status"], dict)
    ):
        raise ValueError("Unexpected job structure")
    public = list(prompt[:5])
    public[3] = {k: v for k, v in public[3].items() if k not in SENSITIVE}
    return dict(row, prompt=public)


class Store:
    def __init__(self, db):
        self.db = db
        db.execute("PRAGMA secure_delete=ON")
        db.execute("PRAGMA journal_mode=TRUNCATE")
        db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
        self.keys = {r[0] for r in db.execute("SELECT id FROM jobs")}

    @classmethod
    def open(cls, path):
        path = Path(path)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        return cls(sqlite3.connect(path, check_same_thread=False, timeout=2))

    def read(self):
        result = {}
        for key, data in self.db.execute("SELECT id, data FROM jobs ORDER BY rowid"):
            try:
                result[key] = clean(key, json.loads(data))
            except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
                LOG.warning("[Q21] Skipped an invalid saved job")
        return result

    def seed(self, history):
        if not self.keys.issubset(history):
            raise ValueError("Import would remove saved jobs")
        self.sync(history, history, strict=True)

    def sync(self, history, changed, *, strict=False):
        # Only encode new jobs. Mirror the UI's explicit removals and ComfyUI's own history limit.
        removed = self.keys.difference(history)
        updates = set(changed).union(history.keys() - self.keys)
        with self.db:
            self.db.executemany("DELETE FROM jobs WHERE id=?", ((k,) for k in removed))
            for key in history:
                if key in updates:
                    try:
                        data = json.dumps(clean(key, history[key]), ensure_ascii=False, allow_nan=False)
                    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
                        if strict:
                            raise
                        LOG.warning("[Q21] Unsupported history entry retained in memory only")
                        self.db.execute("DELETE FROM jobs WHERE id=?", (key,))
                        continue
                    self.db.execute(
                        "INSERT INTO jobs VALUES (?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data",
                        (key, data),
                    )
        self.keys = set(history)


def attach(server, store):
    queue = server.prompt_queue
    if getattr(queue, "_q21_history", False):
        return

    def wrap(original, completed):
        @wraps(original)
        def call(*args, **kwargs):
            with queue.mutex:
                changed = ()
                if completed:
                    item = args[0] if args else kwargs.get("item_id")
                    task = queue.currently_running.get(item)
                    if task:
                        changed = (task[1],)
                result = original(*args, **kwargs)
                try:
                    store.sync(queue.history, changed)
                except Exception as exc:
                    LOG.warning(
                        "[Q21] History write failed (%s), keeping memory history", type(exc).__name__
                    )
                return result

        return call

    with queue.mutex:
        if queue.history or queue.currently_running:
            raise RuntimeError("Restore only during server startup")
        jobs = store.read()
        complete = wrap(queue.task_done, True)
        remove = wrap(queue.delete_history_item, False)
        clear = wrap(queue.wipe_history, False)
        queue.history.update(jobs)
        if jobs:
            server.number = max(server.number, max(abs(j["prompt"][0]) for j in jobs.values()) + 1)
        queue.task_done, queue.delete_history_item, queue.wipe_history = complete, remove, clear
        queue._q21_history = True
    LOG.info("[Q21] Local history enabled, restored %d jobs", len(jobs))


def install():
    path = os.environ.get("Q21_HISTORY_PATH")
    if not path:
        return
    try:
        from server import PromptServer

        attach(PromptServer.instance, Store.open(path))
    except Exception as exc:
        LOG.warning("[Q21] Local history unavailable (%s), using memory only", type(exc).__name__)
