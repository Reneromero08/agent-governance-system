"""Offline checks. Run with AGS_LAB_SCRATCH set to an allocated test payload."""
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

        def fake(cmd, folder, env, prompt, run):
            self.calls.append(cmd)
            sid = ("ses_" + str(len(self.calls)) if "--session" not in cmd or "--fork" in cmd
                   else cmd[cmd.index("--session") + 1])
            (run / "session-id.txt").write_text(sid)
            return sid, "test answer", {}

        self.enterContext(patch.object(ask, "stream", fake))
        self.m = pack.build(self.root, self.out, ["."], [], 5000)

    def send(self, *args):
        return ask.ask(self.out, *args, send=self.m["id"])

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
