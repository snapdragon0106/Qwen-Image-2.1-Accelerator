import json
import sqlite3
import threading
import unittest
from types import SimpleNamespace
from extensions.qwen21 import local_history


def record(key, number=1):
    return dict(
        prompt=[number, key, {}, {"extra_pnginfo": {"workflow": {"id": "a"}}}, ["5"]],
        outputs={"5": {"images": [{"type": "output", "filename": "test.png"}]}},
        status={"status_str": "success", "messages": []},
        meta={},
    )


class Queue:
    def __init__(self):
        self.history = {}
        self.mutex = threading.RLock()
        self.currently_running = {}

    def task_done(self, item_id, history_result, status=None, process_item=None):
        task = self.currently_running.pop(item_id)
        self.history[task[1]] = history_result

    def delete_history_item(self, id_to_delete):
        self.history.pop(id_to_delete, None)

    def wipe_history(self):
        self.history = {}


class HistoryTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.addCleanup(self.db.close)
        self.store = local_history.Store(self.db)

    def launch(self):
        server = SimpleNamespace(prompt_queue=Queue(), number=0)
        local_history.attach(server, self.store)
        return server

    def test_restore_without_resubmit(self):
        self.store.seed({"a": record("a", 4)})
        server = self.launch()
        self.assertEqual(server.number, 5)
        self.assertFalse(server.prompt_queue.currently_running)
        self.assertEqual(server.prompt_queue.history, {"a": record("a", 4)})
        q = server.prompt_queue
        q.currently_running[0] = record("b", 5)["prompt"]
        q.task_done(0, record("b", 5))
        self.assertEqual(self.launch().prompt_queue.history, q.history)
        q.delete_history_item("a")
        self.assertEqual(list(self.launch().prompt_queue.history), ["b"])
        q.wipe_history()
        self.assertFalse(self.launch().prompt_queue.history)

    def test_reject_mismatched_id_and_avoid_credentials(self):
        with self.assertRaises(ValueError):
            self.store.seed({"x": record("y")})
        row = record("q")
        row["prompt"][3]["auth_token_comfy_org"] = "secret"
        row["prompt"].append({"api_key_comfy_org": "secret"})
        self.store.seed({"q": row})
        self.assertNotIn("secret", json.dumps(self.store.read()))
        self.assertEqual(len(row["prompt"]), 6)
        self.assertEqual(self.store.read()["q"], record("q"))

    def test_skip_corrupt_entry_and_leave_native_queue_on_write_failure(self):
        self.store.seed({"a": record("a")})
        self.db.execute("INSERT INTO jobs VALUES ('broken', 'invalid')")
        self.assertEqual(list(self.store.read()), ["a"])
        q = self.launch().prompt_queue
        self.db.close()
        q.currently_running[0] = record("b")["prompt"]
        q.task_done(0, record("b"))
        self.assertEqual(list(q.history), ["a", "b"])

    def test_trim_evicted_and_overwritten_ids(self):
        self.store.seed({"x": record("x"), "y": record("y")})
        q = self.launch().prompt_queue
        q.history.pop("x")
        q.currently_running[2] = record("y", 2)["prompt"]
        q.task_done(item_id=2, history_result=record("y", 2))
        self.assertEqual(self.store.read(), {"y": record("y", 2)})

    def test_unserializable_job_does_not_prevent_later_jobs_or_delete(self):
        self.store.seed({"old": record("old")})
        q = self.launch().prompt_queue
        bad = record("bad")
        bad["outputs"]["5"]["custom"] = object()
        for i, row in enumerate([bad, record("ok")]):
            q.currently_running[i] = row["prompt"]
            q.task_done(i, row)
        q.delete_history_item("old")
        self.assertEqual(self.store.read(), {"ok": record("ok")})
        self.assertIn("bad", q.history)

    def test_initial_import_cannot_clear_saved_jobs(self):
        self.store.seed({"a": record("a")})
        with self.assertRaises(ValueError):
            self.store.seed({"b": record("b")})
        self.assertEqual(self.store.read(), {"a": record("a")})
