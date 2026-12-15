"""Offline checks. Set AGS_LAB_SCRATCH to a disk-backed test directory."""
import contextlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import ask
import pack


class Birdseye(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = pack.scratch(os.environ["AGS_LAB_SCRATCH"])

    def setUp(self):
        folder = Path(tempfile.mkdtemp(dir=self.work))
        self.root = folder / "input"
        self.out = folder / "out"
        self.root.mkdir()
        self.enterContext(contextlib.chdir(self.root))
        files = {"a.md": "Intro 🐦", "b.md": "Intro 🐦", "main.py": "pass",
                 "old/data.md": "history", "credentials.json": "filtered",
                 "leak.py": "api_" + "key = " + "x"*20, "binary.txt": "\0"}
        for name, text in files.items():
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(text)
        (self.root / "link.md").symlink_to("a.md")
        (self.root / "draft.md").write_text("local draft")
        names = "\0".join([*files, "link.md"]).encode()
        self.enterContext(patch.object(pack, "git", lambda r, op, *a: b"1"*40 if op == "rev-parse" else names))
        self.enterContext(patch.object(pack, "token_counter", return_value=("bytes", lambda t: len(t.encode()))))
        self.enterContext(patch.object(ask.shutil, "which", return_value="opencode"))
        self.preflight = self.enterContext(patch.object(ask, "preflight"))
        self.enterContext(patch.object(ask, "verify_session"))
        self.calls = []
        self.tokens = {}

        def fake(cmd, folder, env, prompt, run):
            self.calls.append(cmd)
            sid = ("ses_" + str(len(self.calls)) if "--session" not in cmd or "--fork" in cmd
                   else cmd[cmd.index("--session") + 1])
            (run / "session-id.txt").write_text(sid)
            event = {"type": "step_finish", "sessionID": sid,
                     "part": {"reason": "stop", "tokens": self.tokens}}
            (run / "events.jsonl").write_text(json.dumps(event) + "\n")
            return sid, "test answer", ask.token_counts(self.tokens)

        self.enterContext(patch.object(ask, "stream", fake))
        self.m = pack.build(self.root, self.out, ["."], [], 5000)

    def send(self, *args):
        return ask.ask(self.out, *args, send=self.m["id"])

    def test_shared_run_without_codex(self):
        fixture = Path(__file__).resolve().parents[1] / "fixtures/cache_usage.json"
        samples = json.loads(fixture.read_text())
        with patch.dict(os.environ, CODEX_THREAD_ID="", AGS_LAB_SCRATCH=""), \
                patch.object(pack.shutil, "which", return_value=None):
            first = pack.destination(None, self.root)
            self.assertEqual(first.parent, pack.RUNS)
            self.assertNotEqual(first, pack.destination(None, self.root))
            self.assertFalse(pack.eligible("LAW/CONTRACTS/_runs/birdseye/x/PACK_PART1.md"))
            self.assertEqual(pack.payloads(), {pack.RUNS})
            with self.assertRaises(ValueError):
                pack.scratch(self.work)
            with patch.object(pack, "RUNS", self.root / "LAW/CONTRACTS/_runs/birdseye"):
                self.out = pack.RUNS / first.name
                self.m = pack.build(self.root, self.out, ["."], [], 5000)
                self.assertEqual(pack.check(self.out)["id"], self.m["id"])
        self.tokens = samples["prime"]
        self.send("prime")
        for name in ("research", "architecture"):
            self.tokens = samples[name]
            self.send("fork", name, "Evidence?")
        self.tokens = samples["resume"]
        self.send("resume", "research", "Follow-up?")
        self.assertEqual(ask.usage_report(self.out)["forks_cached_pct"], samples["forks_cached_pct"])

    def test_mount_and_storage_guards(self):
        with patch.object(pack.subprocess, "check_output", return_value="tmpfs"):
            with self.assertRaisesRegex(ValueError, "disk-backed"):
                pack.scratch(pack.RUNS / "future")
        with patch.object(pack, "RUNS", self.out.parent):
            with self.assertRaisesRegex(ValueError, "symlinks"):
                pack.scratch(self.root / "link.md")
        with patch.object(pack.subprocess, "check_output", return_value="ext4"), \
                patch.object(pack.subprocess, "run") as git_check:
            git_check.return_value.returncode = 1
            with self.assertRaisesRegex(ValueError, "Git ignored"):
                pack.destination(None, self.root)
        with patch.dict(os.environ, CODEX_THREAD_ID="test", AGS_LAB_SCRATCH=str(self.work)), \
                patch.object(pack.shutil, "which", return_value=None):
            with self.assertRaises(ValueError):
                pack.scratch(self.work)

    def test_lab_scope_after_relocation(self):
        lab = pack.REPO / "THOUGHT/LAB"
        with contextlib.chdir(lab):
            pack.check_scope(lab / "EIGEN_HOLO")
            with self.assertRaisesRegex(ValueError, "Lab root"):
                pack.check_scope(pack.REPO)
        with contextlib.chdir(pack.REPO):
            pack.check_scope(pack.REPO)
            with self.assertRaisesRegex(ValueError, "run outputs"):
                pack.check_scope(pack.RUNS)

    def test_scope_filter_and_alias(self):
        self.assertEqual(set(self.m["included"]), {"a.md", "b.md", "main.py", "old/data.md"})
        self.assertEqual(self.m["included"]["b.md"], {"same_as": "a.md"})
        draft = pack.build(self.root, self.out.parent / "draft", [], ["draft.md"], 1000)
        self.assertEqual(draft["included"], {"draft.md": "full"})

    def test_byte_boundaries(self):
        self.assertEqual(list(pack.split_parts(["🐦", "abc", "d"], 4)), ["🐦".encode(), b"abcd"])
        with self.assertRaises(ValueError):
            list(pack.split_parts(["🐦"], 3))

    def test_drift_and_integrity(self):
        (self.root / "a.md").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Stale"):
            pack.check(self.out)
        pack.check(self.out, live=False)
        (self.out / "PACK_PART1.md").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            pack.check(self.out, live=False)

    def test_local_preview_and_review_gate(self):
        self.assertFalse(ask.ask(self.out, "prime")["sent"])
        with self.assertRaises(ValueError):
            ask.ask(self.out, "prime", send="wrong")
        self.preflight.assert_not_called()

    def test_one_base_two_forks_resume(self):
        base = self.send("prime")["session"]
        first = self.send("fork", "research", "Evidence?")
        design = self.send("fork", "design", "Alternatives?", "refactor")
        resumed = self.send("resume", "design", "Verify?")
        self.assertEqual(resumed["session"], design["session"])
        self.assertEqual(resumed["mode"], "refactor")
        self.assertEqual(len({base, first["session"], design["session"]}), 3)
        self.assertEqual(ask.sessions(self.out)["forks"]["research"]["turns"], 1)
        self.assertEqual(["-f" in c for c in self.calls], [True, False, False, False])
        self.assertEqual(["--fork" in c for c in self.calls], [False, True, True, False])
        self.assertEqual([c[c.index("--session")+1] for c in self.calls[1:]], [base, base, design["session"]])
        with self.assertRaises(ValueError):
            self.send("prime")
        with self.assertRaises(ValueError):
            ask.ask(self.out, "resume", "design", "Stale?", snapshot=True)

    def test_wrong_fork_or_swapped_id(self):
        self.send("prime")
        self.send("fork", "research", "Question?")
        path = self.out / "forks/research/session.json"
        original = json.loads(path.read_text())
        for change in ({"fork": "design"}, {"session": "ses_other"}):
            path.write_text(json.dumps(original | change))
            with self.assertRaises(ValueError):
                self.send("resume", "research", "More?")
        self.assertEqual(len(self.calls), 2)

    def test_local_usage_weights_only_first_fork_turns(self):
        self.tokens = dict(input=500, cache=dict(read=0, write=0))
        self.send("prime")
        self.tokens = dict(input=5, cache=dict(read=90, write=5))
        self.send("fork", "a", "First?")
        self.tokens = dict(input=30, cache=dict(read=270, write=0))
        self.send("resume", "a", "More?")
        self.tokens = dict(input=5, cache=dict(read=5, write=0))
        self.send("fork", "b", "Second?")
        self.preflight.reset_mock()
        report = ask.usage_report(self.out)
        self.preflight.assert_not_called()
        self.assertEqual(report["forks_cached_pct"], 86.36)
        self.assertEqual({(t["action"], t["fork"]): t["cached_pct"] for t in report["turns"]},
                         {("prime", ""): 0, ("fork", "a"): 90, ("resume", "a"): 90, ("fork", "b"): 50})

    def test_missing_usage_and_inconsistent_old_turn(self):
        self.send("prime")
        self.send("fork", "a", "First?")
        self.send("resume", "a", "More?")
        report = ask.usage_report(self.out)
        self.assertIsNone(report["forks_cached_pct"])
        self.assertTrue(all(r["cached_pct"] is None for r in report["turns"]))
        self.assertIsNone(ask.cached_percent([dict(input=0, cache_read=0, cache_write=0)]))
        log = self.out / "forks/a/turn-0001/events.jsonl"
        event = json.loads(log.read_text())
        event["part"]["tokens"] = {"input": 3}
        log.write_text(json.dumps(event))
        with self.assertRaisesRegex(ValueError, "Usage mismatch"):
            ask.usage_report(self.out)

    def test_reopen_by_base_and_discover_only_this_project(self):
        base = self.send("prime")["session"]
        data = self.out.parent / "data"
        self.enterContext(patch.dict(os.environ, XDG_DATA_HOME=str(data)))
        self.enterContext(patch.object(ask, "payloads", return_value={self.work}))
        self.assertEqual(ask.packs(self.root), [])
        dbpath = ask.db_path(os.environ)
        dbpath.parent.mkdir(parents=True)
        with contextlib.closing(sqlite3.connect(dbpath)) as db:
            db.execute("CREATE TABLE session_v2(id, directory, title, fork_session_id, "
                       "parent_id, idle_outcome, time_created)")
            db.execute("INSERT INTO session_v2 VALUES(?,?,?,NULL,NULL,'succeeded',1)",
                       (base, str(self.out), "Birdseye " + self.m["id"][:16]))
            db.commit()
        self.assertEqual(ask.packs(self.root.parent), [])
        self.assertEqual([r["base"] for r in ask.packs(self.root)], [base])
        with patch.object(ask, "scratch", side_effect=Path):
            self.assertEqual(ask.locate(base), self.out)


if __name__ == "__main__":
    unittest.main()
