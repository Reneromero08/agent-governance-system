"""Offline Frontier tests. No writes to checkout state, live index or graph."""
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import datetime, timezone
import io
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import frontier as f
else:
    import frontier as f


NOW = int(datetime(2026, 12, 14, tzinfo=timezone.utc).timestamp())


def note(tag, state="Replayed", author="Sage", to="Other", lane="study", reply=None):
    body = (f"## 2026-12-14 | {tag} · Title {tag}\n**For** `{lane}`\n"
            f"**From** {author}\n**To** {to}\n**State** {state}\n")
    if reply:
        body += f"**Reply to** {reply}\n"
    return f.board.Message(*next(f.board.posts(body + "private evidence")))


def finding(tag="RESULT-01", **options):
    body = note(tag, **options).body + """
**Outcome** Refuted
**Finding** Overlap misses rotation gain
**Conditions** Orthogonal transforms only
**Evidence:** Synthetic benchmark with shuffled pairs
**Next:** Test paired retrieval
**Limits:** No field data"""
    return f.board.Message(*next(f.board.posts(body)))


def relying(msg, *sources):
    body = msg.body + "\n**Depends on** " + " ".join(f"{s.tag}@{s.version}" for s in sources)
    return f.board.Message(*next(f.board.posts(body)))


class Frontier(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(f.SCHEMA)
        self.files = {"area/study/input.py": "a" * 64, "lab/peer/code.py": "b" * 64}
        self.posts = {}
        for mock in [patch.object(f, "messages", return_value=self.posts),
                     patch.object(f, "inventory", side_effect=lambda: set(self.files)),
                     patch.object(f, "graph_links", return_value={}),
                     patch.object(f, "digest", side_effect=self.files.__getitem__)]:
            self.enterContext(mock)

    def manage(self, action, reader="ada", now=NOW, **options):
        args = SimpleNamespace(action=action, reader=reader, **options)
        with self.db:
            return f.manage(self.db, args, now)

    def check(self, reader="ada", now=NOW, preview=False, explain=None, lanes=("study",), show_all=False):
        stream = io.StringIO()
        with self.db, redirect_stdout(stream):
            f.deliver(self.db, reader, list(f.events(self.db, reader, list(lanes), now)), preview, explain, show_all)
        return stream.getvalue()

    def test_independent_alerts_deduplication_and_priority(self):
        for i in range(7):
            tag = f"MSG-0{i}"
            self.posts[tag] = note(tag)
        self.posts["HELP-01"] = note("HELP-01", "Request", to="Ada", lane="external")
        preview = self.check(preview=True)
        self.assertEqual(preview, self.check())
        self.assertTrue(preview.startswith("REQUEST HELP-01"))
        self.assertNotIn("private evidence", preview)
        self.assertNotIn("pending", preview)
        self.assertEqual(preview.count("REPLAYED MSG-"), 7)
        other = self.check("al")
        self.assertNotIn("HELP-01", other)
        self.assertIn("MSG-00", other)
        self.assertEqual(self.check(), "No updates.\n")
        self.posts["MSG-01"] = note("MSG-01", "Done")
        self.assertIn("DONE MSG-01", self.check())

    def test_read_headline_cannot_mask_unseen_siblings_or_edits(self):
        self.posts["NEW-03"] = note("NEW-03", reply="OLD-01")
        self.posts["MID-02"] = note("MID-02", reply="OLD-01")
        self.posts["OLD-01"] = note("OLD-01")
        first = self.check()
        self.assertIn("NEW-03", first)
        self.assertIn("+2 pending", first)
        self.assertNotIn("OLD-01", first)
        self.assertIn("MID-02", self.check())
        self.assertIn("OLD-01", self.check())
        self.assertEqual(self.check(), "No updates.\n")
        self.posts["MID-02"] = note("MID-02", state="Done", reply="OLD-01")
        self.assertIn("DONE MID-02", self.check())
        preview = self.check("ben", preview=True, show_all=True)
        self.assertEqual(len(preview.splitlines()), 3)
        self.assertEqual(preview, self.check("ben", show_all=True))
        self.assertEqual(self.check("ben"), "No updates.\n")

    def test_outcome_envelope_requires_replayed_result_and_boundaries(self):
        body = finding().body
        f.board.card("RESULT-01.md", body)
        for broken in (body.replace("Refuted", "Maybe"), body.replace("Replayed", "Lead"),
                       body + "\n**Outcome** Supported", body.replace("**Conditions**", ""),
                       body.replace("**Evidence:**", ""), body.replace("**Next:**", ""),
                       body.replace("**Limits:**", ""), body.replace("**Finding**", "")):
            with self.assertRaises(ValueError):
                f.board.card("RESULT-01.md", broken)

    def test_recall_includes_legacy_history_and_out_of_lane_corrections_without_writes(self):
        self.posts["RESULT-01"] = finding()
        self.posts["OLD-01"] = f.board.Message("OLD-01", "2026-12-12 | OLD-01 · Old control",
                                              {"study"}, "## Old\nRotation and overlap")
        def recall(*args):
            with patch.object(f, "database", side_effect=AssertionError), redirect_stdout(io.StringIO()) as out:
                f.main(["recall", *args])
                return out.getvalue()
        self.assertNotIn("OLD-01", recall())
        self.assertIn("Archive OLD-01", recall("rotation_OVERLAP"))
        self.assertIn("[Orthogonal transforms only]", recall("--outcome", "refuted"))
        self.assertNotIn("RESULT-01", recall("overlap missing"))
        self.assertNotIn("RESULT-01", recall("Other"))
        self.assertNotIn("RESULT-01", recall("--lane", "elsewhere"))
        self.posts["FIX-02"] = note("FIX-02", "Superseded", lane="elsewhere", reply="RESULT-01")
        result = recall("rotation", "--lane", "study")
        self.assertIn("RECHECK RESULT-01", result)
        self.assertIn("FIX-02", result)
        self.assertNotIn("REFUTED", result)

    def test_watch_cross_lane_results_deduplication_and_corrections(self):
        self.posts["RESULT-01"] = finding(lane="other")
        self.posts["RESULT-02"] = finding("RESULT-02", reply="RESULT-01", lane="other")
        self.assertEqual(self.check(), "No updates.\n")
        self.manage("watch", topic="rotation OVERLAP")
        self.assertIn("Watch overlap rotation", self.manage("status"))
        self.assertEqual(self.check("ben"), "No updates.\n")
        self.assertEqual(self.check().count("WATCH REFUTED"), 2)
        self.assertEqual(self.check(lanes=("other",)), "No updates.\n")
        self.posts["FIX-02"] = note("FIX-02", "Superseded", lane="elsewhere", reply="RESULT-01")
        self.assertIn("RECHECK RESULT-01 (Superseded reply: FIX-02)", self.check())
        self.manage("unwatch", topic="overlap rotation")
        self.posts["RESULT-03"] = finding("RESULT-03", lane="other")
        self.assertEqual(self.check(), "No updates.\n")
        with self.assertRaises(ValueError):
            self.manage("watch", topic="***")

    def test_dependency_envelope_and_staged_graph_integrity(self):
        a, b = note("A-01"), note("B-01")
        dependent = relying(b, a)
        f.board.card("B-01.md", dependent.body)
        for invalid in (relying(a, a).body, relying(b, a, a).body, dependent.body[:-1],
                        dependent.body + "\n**Depends on** A-01", dependent.body.replace(a.version, "xyz")):
            with self.assertRaises(ValueError):
                f.board.card("B-01.md", invalid)
        with patch.object(f.board.subprocess, "check_output", return_value=b"area/study/file\x00"):
            self.assertEqual(f.board.check_routes(dependent.body + "\n" + a.body), [])
            self.assertIn("B-01 depends on missing post A-01", f.board.check_routes(dependent.body))
            with self.assertRaisesRegex(ValueError, "Circular evidence"):
                f.board.check_routes(dependent.body + "\n" + relying(a, b).body)

    def test_cite_impact_diamond_and_ordinary_reply(self):
        a = note("A-01")
        b, c = relying(note("B-01"), a), relying(note("C-01"), a)
        d = relying(finding("D-01"), b, c)
        reply = note("E-01", reply=a.tag)
        self.posts.update({m.tag: m for m in (d, b, reply, c, a)})
        with patch.object(f, "database", side_effect=AssertionError), redirect_stdout(io.StringIO()) as out:
            f.main(["cite", "A-01", "A-01"])
            self.assertEqual(out.getvalue().strip(), "**Depends on** A-01@" + a.version)
            f.main(["impact", "A-01"])
        self.assertIn("3 downstream", out.getvalue())
        self.assertEqual(out.getvalue().count("D-01"), 2)  # ID and synthetic title
        self.assertNotIn("E-01", out.getvalue())
        self.posts[a.tag] = note(a.tag, state="Done")
        changes = f.corrections(self.posts)
        self.assertEqual(set(changes), {b.tag, c.tag, d.tag})
        self.assertEqual(len(changes[d.tag]), 1)
        self.assertIn("changed A-01@", f.summary(d, changes))
        with self.assertRaisesRegex(ValueError, "Review D-01"):
            f.cite(self.posts, [d.tag])
        self.posts.pop(a.tag)
        self.assertIn("missing A-01", f.summary(d, f.corrections(self.posts)))

    def test_transitive_supersession_reaches_author_outside_lane_and_recall(self):
        a = note("A-01", lane="source")
        b = relying(note("B-01", lane="shared"), a)
        d = relying(finding("D-01", author="Ada"), b)
        self.posts.update({m.tag: m for m in (d, b, a)})
        self.assertEqual(self.check(lanes=()), "No updates.\n")
        self.assertIn("REFUTED D-01", self.check("ben"))
        self.posts["FIX-01"] = note("FIX-01", "Superseded", lane="external", reply=a.tag)
        for reader, lanes in (("ada", ()), ("ben", ("study",))):
            out = self.check(reader, lanes=lanes)
            self.assertIn("RECHECK D-01 (Superseded reply: FIX-01)", out)
            self.assertNotIn("REFUTED", out)
            self.assertEqual(self.check(reader, lanes=lanes), "No updates.\n")
        with redirect_stdout(io.StringIO()) as out:
            f.main(["recall", "rotation", "--lane", "study"])
        self.assertIn("RECHECK D-01", out.getvalue())

    def test_local_pin_drift_and_restoration_are_reader_specific(self):
        path = "area/study/input.py"
        a = note("A-01", lane="source")
        b = relying(finding("B-01", author="Ada"), a)
        self.posts.update({m.tag: m for m in (a, b)})
        self.manage("pin", path=path, tag=a.tag, sha256=None)
        for _ in range(2):
            self.files[path] = "b" * 64
            self.assertIn("RECHECK B-01 (local pin A-01)", self.check())
            self.assertNotIn("RECHECK", self.check("ben"))
            self.assertEqual(self.check(), "No updates.\n")
            self.files[path] = "a" * 64
            self.assertEqual(self.check(), "No updates.\n")

    def test_every_lane_finding_keeps_its_conditions_even_in_one_thread(self):
        self.posts["RESULT-01"] = finding()
        for n in range(2, 7):
            tag = f"RESULT-0{n}"
            self.posts[tag] = finding(tag, reply="RESULT-01")
        output = self.check()
        self.assertEqual(output.count("REFUTED RESULT-"), 6)
        self.assertEqual(output.count("[Orthogonal transforms only]"), 6)
        self.assertNotIn("private evidence", output)
        self.assertEqual(self.check(), "No updates.\n")

    def test_escalation_is_separate_from_delivery_and_not_consent(self):
        self.posts["ASK-01"] = note("ASK-01", "Request", "Ada", "Ben")
        self.posts["R-01"] = note("R-01", "Done", "Other", "Ada", reply="ASK-01")
        self.assertNotIn("UNANSWERED", self.check(now=NOW + 86399))
        self.assertIn("UNANSWERED ASK-01", self.check(now=NOW + 86400))
        self.assertNotIn("UNANSWERED", self.check(now=NOW + 172800))
        self.posts["R-02"] = note("R-02", "Accepted", "Ben", "Ada", reply="ASK-01")
        self.assertEqual(set(f.escalations(self.posts, NOW + 172800)), {"R-02"})
        self.posts["R-03"] = note("R-03", "Done", "Ben", "Ada", reply="R-02")
        self.assertIn("R-02", list(f.escalations(self.posts, NOW + 172800)))
        reply = self.posts["R-03"]
        self.posts[reply.tag] = replace(reply, body=reply.body + "\n**Evidence:** Verified output")
        self.assertFalse(list(f.escalations(self.posts, NOW + 172800)))
        self.assertNotIn("REQUEST ASK-01", self.check("ben", now=NOW + 172800))
        self.posts["R-04"] = note("R-04", "Blocked", "Ben", "Ada", reply="R-02")
        self.assertIn("STALLED R-04", self.check(now=NOW + 86400))

    def test_output_failure_cannot_consume_a_delivery(self):
        self.posts["N-01"] = note("N-01")
        with redirect_stdout(io.StringIO()) as out:
            with patch.object(out, "flush", side_effect=BrokenPipeError), self.assertRaises(BrokenPipeError):
                with self.db:
                    f.deliver(self.db, "ada", list(f.events(self.db, "ada", ["study"], NOW)), False, None)
        self.assertIn("N-01", self.check())

    def test_lease_overlap_renewal_expiry_and_stale_release(self):
        folder = "_refactor"
        child = "_refactor/board.py"
        self.manage("claim", path=child, minutes=2)
        with self.assertRaisesRegex(ValueError, "Conflict"):
            self.manage("claim", "ben", path=folder, minutes=1)
        with self.assertRaises(ValueError):
            self.manage("renew", "ben", id=1, minutes=3)
        self.manage("renew", now=NOW+60, id=1, minutes=3)
        self.assertIn("LEASE #1", self.check("ben", now=NOW+180, lanes=(folder,)))
        self.assertEqual(self.manage("leases", now=NOW+240), ["No active leases."])
        self.manage("claim", now=NOW+240, path=folder, minutes=1)
        with self.assertRaises(ValueError):
            self.manage("release", now=NOW+241, id=1)
        self.manage("release", now=NOW+241, id=2)
        self.assertFalse(f.overlap("area/test", "area/test2"))

    def test_pins_detect_edit_restoration_missing_file_and_supersession(self):
        path = "area/study/input.py"
        self.posts["P-01"] = note("P-01", lane="unknown")
        with self.assertRaises(ValueError):
            self.manage("pin", path=path, tag="P-01", sha256="0"*64)
        self.manage("pin", path=path, tag="P-01", sha256=None)
        self.assertEqual(self.check(), "No updates.\n")
        for _ in range(2):
            self.files[path] = "b" * 64
            self.assertIn("RECHECK P-01 file", self.check())
            self.assertEqual(self.check(), "No updates.\n")
            self.files[path] = "a" * 64
            self.check()
        self.posts["P-01"] = note("P-01", "Done", lane="unknown")
        self.assertIn("RECHECK P-01 card", self.check())
        self.files.pop(path)
        self.assertIn("untracked", self.check())
        self.posts["P-02"] = note("P-02", "Superseded", lane="unknown", reply="P-01")
        self.assertIn("RECHECK P-02", self.check())
        self.manage("unpin", tag="P-01", path=path)
        self.assertEqual(self.manage("status"), ["No saved subscriptions, watches or pins."])

    def test_graph_receipts_once_per_reader_and_revision(self):
        def alert(sources, destinations, tracked, notices):
            notices.extend([("cuts", "lab/peer/code.py", "area/study/input.py",
                             "hash_ref", self.files["lab/peer/code.py"])] * 2)
            return {}
        with patch.object(f, "graph_links", side_effect=alert):
            self.assertEqual(self.check(preview=True).count("ags-graph brief cuts"), 1)
            self.assertIn("GRAPH hash_ref", self.check())
            self.assertEqual(self.check(), "No updates.\n")
            self.assertIn("GRAPH hash_ref", self.check("al"))
            self.files["lab/peer/code.py"] = "c" * 64
            self.assertIn("GRAPH hash_ref", self.check())

    def test_graph_is_scoped_current_and_one_hop(self):
        db = self.db
        db.executescript("""CREATE TABLE meta(key,value);
            CREATE TABLE files(path,sha,tracked);
            CREATE TABLE edges(src,dst,kind,basis);""")
        db.execute("INSERT INTO meta VALUES('root',?)", (str(f.LAB.parents[1]),))
        a, b = ["THOUGHT/LAB/" + p for p in self.files]
        db.executemany("INSERT INTO files VALUES(?,?,1)", zip((a,b), self.files.values()))
        db.execute("INSERT INTO edges VALUES(?,?,'mentions','inferred')", (b,a))
        def links():
            return f.links(db, {"area/study"}, {"peer":"lab/peer"}, set(self.files))
        self.assertEqual(links(), {})
        for kind in ("imports", "loads", "invokes"):
            db.execute("UPDATE edges SET kind=?,basis='ambiguous'", (kind,))
            self.assertEqual(links(), {})
            db.execute("UPDATE edges SET basis='inferred'")
            self.assertEqual(links()["peer"][0], kind)
        db.execute("UPDATE files SET tracked=0 WHERE path=?", (a,))
        self.assertEqual(links(), {})
        db.execute("UPDATE files SET tracked=1")
        self.files["area/study/input.py"] = "changed"
        self.assertEqual(links(), {})
        db.execute("UPDATE meta SET value='another root'")
        with self.assertRaises(ValueError):
            links()

    def test_subscription_and_independent_graph_results(self):
        with patch.object(f.Path, "is_dir", return_value=True):
            self.manage("subscribe", path="area/study")
        self.assertIn("Graph area/study", self.manage("status"))
        self.posts.update({tag: note(tag, lane="peer") for tag in ("X-01", "X-02")})
        with patch.object(f, "graph_links", return_value={"peer":("reuse","source","peer")}) as graph:
            self.assertIn("reuse via source and peer", self.check(lanes=(), explain="X-01"))
            self.assertEqual(graph.call_args.args[0], {"area/study"})
            self.assertEqual(self.check(lanes=()).count("GRAPH"), 2)
            self.assertEqual(self.check(lanes=()), "No updates.\n")
        self.manage("unsubscribe", path="area/study")
        self.assertEqual(self.check(lanes=()), "No updates.\n")

    def test_offline_graph_does_not_block_direct_reply(self):
        self.posts["X-01"] = note("X-01", to="Ada and Ben", lane="peer")
        with patch.object(f, "graph_links", side_effect=sqlite3.OperationalError):
            out = self.check()
            self.assertIn("Graph unavailable", out)
            self.assertIn("DIRECT X-01", out)
            self.assertEqual(self.check(), "No updates.\n")

    def test_reject_unsafe_paths_and_ambiguous_routes(self):
        for name in (".", "../file", "/etc/hosts", ".git/config", "_refactor/.board-local/db"):
            with self.assertRaises(ValueError):
                f.relative(name)
        self.assertEqual(f.folders({"a/x/item", "b/x/item"}, ["x"]), {})

    def test_qualified_primary_lane_uses_only_the_requested_graph_scope(self):
        self.files["other/study/file.py"] = "b" * 64
        with patch.object(f, "graph_links", return_value={}) as graph:
            for lane in ("study", "area/stud", "missing/study", "../study", "/area/study"):
                self.check(lanes=(lane,), preview=True)
                self.assertEqual(graph.call_args.args[0], set())
            self.check(lanes=("area/study", "study"), preview=True)
            self.assertEqual(graph.call_args.args[0], {"area/study"})

    def test_checkout_hash_cache_compares_each_pin_and_expires_between_reads(self):
        name = "area/study/input.py"
        with patch.object(f, "digest", return_value="old") as digest:
            current = f.checkout_validator(self.files)
            self.assertTrue(current(name, "old"))
            self.assertFalse(current(name, "other"))
            self.assertFalse(current("unknown", "old"))
            digest.assert_called_once_with(name)
            digest.return_value = "new"
            self.assertFalse(f.checkout_validator(self.files)(name, "old"))


if __name__ == "__main__":
    unittest.main()
