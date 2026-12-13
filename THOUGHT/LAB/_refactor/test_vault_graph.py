"""Exercise graph and backup boundaries without local notes, disk fixtures or network."""
from io import BytesIO
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import connections, repo_graph, shizzle_source as source, vault_graph as graph
    from . import vault_backup, vault_results, vault_source
else:
    import connections
    import repo_graph
    import shizzle_source as source
    import vault_graph as graph
    import vault_backup
    import vault_results
    import vault_source


class VaultTests(unittest.TestCase):
    def test_historical_qgt_paths_only_match_unique_tracked_modules(self):
        path = "THOUGHT/LAB/_lib/qgt_lib/python/qgt_phase.py"
        spelling = r"THOUGHT\LAB\EIGEN_ALIGNMENT\qgt_lib\python\qgt_phase.py"
        self.assertFalse(graph.qgt_targets({path, spelling.replace("\\", "/")}))
        self.assertFalse(graph.qgt_targets({"other/qgt_lib/python/qgt_phase.py"}))
        self.assertEqual(graph.qgt_targets({path}), {"qgt_phase.py": path})
        self.assertEqual(graph.QGT.findall("Read " + spelling), ["qgt_phase.py"])
        self.assertEqual(graph.QGT.findall("qgt_lib/python/qgt.py:74-103"), ["qgt.py"])
        for text in ("../qgt_lib/python/qgt.py", "/tmp/qgt_lib/python/qgt.py",
                     "other/qgt_lib/python/qgt.py", "qgt_lib/python/qgt.py.bak"):
            self.assertFalse(graph.QGT.search(text))

    def test_cross_project_card_skips_missing_notes_and_flags_new_evidence(self):
        with patch.object(vault_results, "git", return_value="100644 blob example"), \
             patch.object(vault_results, "read_note", side_effect=[True]*4 + [None]) as note, \
             patch.object(vault_results, "blob", return_value="a") as blob:
            text = " ".join(vault_results.cross_project("HEAD"))
            self.assertIn("31 historical texts", text)
            self.assertIn("packet 58", text)
            self.assertIn("230 sparse shapes", text)
            self.assertIn("507 likelihood groups", text)
            self.assertNotIn("Torus harmonics", text)
            note.side_effect = [True]*4 + [None]
            blob.side_effect = lambda rev, path: rev
            stale = " ".join(vault_results.cross_project("HEAD"))
            self.assertNotIn("31 historical texts", stale)
            self.assertNotIn("packet 58", stale)
            self.assertNotIn("230 sparse shapes", stale)
            self.assertNotIn("507 likelihood groups", stale)
            self.assertIn("Review report changes", stale)

    def test_qualified_alias_requires_unique_full_match(self):
        names = {"a": {"Core/A"}, "old/a": {"Core/A"}}
        self.assertIsNone(graph.resolve_wiki("Missing/A", {}, names))
        self.assertEqual(graph.resolve_wiki("Old/A#h|Title", {}, names), "Core/A")
        names["old/a"].add("Other/A")
        self.assertIsNone(graph.resolve_wiki("Old/A", {}, names))
        self.assertEqual(graph.resolve_wiki("Old/A", {"old/a": "Old/A"}, names), "Old/A")

    def test_ephemeral_join(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript(repo_graph.SCHEMA + connections.SCHEMA)
        path = "THOUGHT/LAB/CAT_CAS/a.md"
        db.execute("INSERT INTO files(path,tracked) VALUES(?,1)", (path,))
        db.execute("INSERT INTO files(path,tracked) VALUES('draft.md',0)")
        db.commit()
        note = vault_source.Note
        notes = {n.name: n for n in (
            note("INDEX.md", {}, b"[[Old#test|title]] [[Other/A]] [[A]]\n"
                 b"[report](file:///ags/THOUGHT/LAB/CAT_CAS/a.md) `CAT_CAS/a.md`\n"
                 b"[draft](file:///ags/draft.md) [other](file:///elsewhere/note)\n"
                 b"```\n[[Core/A]] [fake](file:///ags/fake)\n```"),
            note("Core/A.md", {}, b"# First"),
            note("Architecture/A.md", {"aliases": "Old", "tags": ["two-part"]}, b"Walsh"),
        )}
        with patch.object(graph, "snapshot", return_value=notes):
            overlay = graph.Overlay(db, Path("/ags"))
        self.addCleanup(overlay.close)
        self.assertEqual(overlay.counts, {"wiki": 1, "vault_cites": 1, "vault_path": 1})
        self.assertEqual(overlay.gaps, [("vault/INDEX.md", 3, "draft.md")])
        self.assertEqual(overlay.search("two part", 1), ["vault/Architecture/A.md"])
        self.assertTrue(overlay.current("vault/INDEX.md", notes["INDEX.md"].sha))
        self.assertFalse(overlay.current("vault/INDEX.md", "changed"))
        self.assertEqual(db.execute("SELECT count(*) FROM files").fetchone()[0], 2)
        with self.assertRaises(sqlite3.OperationalError):
            overlay.db.execute("INSERT INTO files(path) VALUES('unexpected')")

    def test_path_citations_resolve_exact_targets_only(self):
        path = "NAVIGATION/CORTEX/README.md"
        repo = {path, "CAPABILITY/images.py", "THOUGHT/LAB/CAT_CAS/r.py"}
        for suffix in ("", ":9,71-77", ":L2-L7"):
            self.assertEqual(graph.citation(path + suffix, repo), path)
        self.assertEqual(graph.citation("CAT_CAS/r.py:3", repo), "THOUGHT/LAB/CAT_CAS/r.py")
        for bad in ("/" + path, "../" + path, path + ":row", "README.md", "missing"):
            self.assertIsNone(graph.citation(bad, repo))
        self.assertIsNone(graph.citation(path, repo | {"THOUGHT/LAB/" + path}))

    def test_refresh_refuses_unavailable_or_staged_note(self):
        with patch.object(vault_results, "read_note", return_value=None), \
             patch.object(vault_results, "update") as update:
            with self.assertRaises(ValueError):
                vault_results.refresh_existing()
            update.assert_not_called()
        with patch.object(vault_results, "read_note", return_value=True), \
             patch.object(vault_results.subprocess, "run", side_effect=[
                 None, vault_results.subprocess.CalledProcessError(1, "diff")]), \
             patch.object(vault_results, "update") as update:
            with self.assertRaises(vault_results.subprocess.CalledProcessError):
                vault_results.refresh_existing()
            update.assert_not_called()

    def test_narrow_graph(self):
        self.assertFalse(set(vault_source.SECTIONS) & {"AI Chats", "Archive"})
        self.assertTrue({"ai chats", "archive", "private"} <= vault_source.EXCLUDE)
        self.assertNotIn("archive", source.SKIP_DIRS)
        self.assertIn("private", source.SKIP_DIRS)

    def test_generated_page_stops_on_manual_changes(self):
        target = Mock()
        target.resolve.return_value = target
        target.read_text.return_value = "written by hand"
        with self.assertRaisesRegex(ValueError, "Hand-edited"):
            vault_results.update(target, "new", write=True)
        target.open.assert_not_called()


class BackupTests(unittest.TestCase):
    def test_do_not_read_past_header(self):
        for header in (b"ai_ignore: true", b"{sensitive: true}", b"sensitive: yes\nsensitive: false",
                       b"sensitive: [", b"Sensitive: 'TRUE'", b"foo: &privacy {sensitive: true}\n<<: *privacy"):
            stream = BytesIO(b"---\n" + header + b"\n---\nbody")
            self.assertTrue(source.private_header(stream))
            self.assertEqual(stream.read(), b"body")
        self.assertFalse(source.private_header(BytesIO(b"---\nsensitive: false\n---\n")))
        self.assertTrue(source.private_header(BytesIO(b"---\ntype: canon\n")))

    def test_credential_guard(self):
        self.assertTrue(source.blocked(b"api_key: " + b"x"*20))
        self.assertFalse(source.blocked(b"api_key: ${EXAMPLE}"))
        self.assertTrue(source.blocked(b"ghp_" + b"x"*30))

    def test_target_must_match(self):
        b = vault_backup.Backup("owner", "vault", 1)
        info = dict(id=1, full_name="owner/vault", private=True, visibility="private",
                    default_branch="main", fork=False, archived=False, permissions={"admin": True})
        for changes in (dict(id=2), dict(private=False), dict(visibility="public"), dict(fork=True)):
            with patch.object(b, "api", side_effect=[dict(login="owner"), info | changes]):
                with self.assertRaisesRegex(ValueError, "destination"):
                    b.target()

    def test_remote_edit_is_not_overwritten(self):
        b = vault_backup.Backup("owner", "vault", 1)
        responses = [{"object": {"sha": "head"}}, {"tree": {"sha": "t"}, "message": "manual"},
                     {"truncated": False, "sha": "t", "tree": []}]
        with patch.object(b, "api", side_effect=responses):
            with self.assertRaisesRegex(ValueError, "Remote edited"):
                b.tip()

    def test_missing_local_file_retained_and_bad_upload_aborted(self):
        b = vault_backup.Backup("owner", "vault", 1)
        note = source.Document("VAULT_MAP.md", b"map")
        remote = {"VAULT_MAP.md": "older", "gone.md": "preserved"}
        b.target = Mock()
        b.tip = Mock(return_value=("head", "t", remote))
        b.upload = Mock(return_value="new")
        b.tree = Mock(return_value={"VAULT_MAP.md": note.blob})
        b.api = Mock()
        with self.assertRaisesRegex(ValueError, "Proposed Git tree"):
            b.sync({note.name: note})
        b.api.assert_not_called()
        b.tree.return_value["gone.md"] = "preserved"
        b.tip.side_effect = [("head", "t", remote), ("after", "new", b.tree.return_value)]
        b.api.side_effect = [{"sha": "after"}, {}]
        b.sync({note.name: note})
        self.assertEqual(b.api.call_args.args[1], {"sha": "after", "force": False})
