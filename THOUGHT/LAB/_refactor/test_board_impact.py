"""Current reply pins are navigation only. No real Git or reader state."""
from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch

if __package__:
    from . import board_api as api, frontier as f
    from .test_frontier import note, relying
    from .test_board_research import append
else:
    import board_api as api
    import frontier as f
    from test_frontier import note, relying
    from test_board_research import append


def pinned(msg, files):
    return append(msg, "\n".join(f"**Artifact** {blob} {path}" for path, blob in files.items()))


class ImpactFollowUps(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(api.board, "markdown_mode", return_value=False))
        self.old = {"a/model.py": "a"*40, "b/model.py": "b"*40, "constant": "c"*40}
        self.current = {"a/model.py": "d"*40, "b/model.py": "e"*40}
        self.source = pinned(note("SRC-01"), self.old)
        self.reply = pinned(note("FIX-02", "Done", reply=self.source.tag), self.current)
        self.posts = {self.source.tag: self.source, self.reply.tag: self.reply}
        self.files = {**self.old, **self.current, "other": "f"*40}
        self.inventory = self.enterContext(patch.object(f.board_verify, "inventory", return_value=self.files))
        self.attachments = self.enterContext(patch.object(f.board_verify, "_local_rows", return_value={}))
        self.local = self.enterContext(patch.object(f.ops, "local_only", return_value=set()))
        self.enterContext(patch.object(f, "messages", return_value=self.posts))
        self.enterContext(patch.object(f, "database", side_effect=AssertionError("reader access")))
        self.enterContext(patch.object(f.board_verify, "receipt", side_effect=AssertionError("executed replay")))

    def cli(self):
        with redirect_stdout(io.StringIO()) as output:
            f.main(["impact", self.source.tag])
        return output.getvalue()

    def evidence(self):
        return api.evidence(self.source.tag, expand=["impact"])

    def test_cli_and_mcp_same_direct_reply_without_an_edge_or_clearance(self):
        text = self.cli()
        self.inventory.assert_called_once()
        self.assertIn("RECHECK SRC-01", text)
        self.assertIn("FOLLOW-UP · file hashes match (2/2 changed) · board.py --one FIX-02", text)
        self.assertTrue(text.endswith("0 downstream\n"))
        result = self.evidence()
        self.assertEqual(result["follow_ups"], [{"id": "FIX-02", "status": "artifacts-match", "changed_files": 2}])
        self.assertEqual(result["downstream"], [])
        self.assertIn("recheck", result)
        self.assertNotIn("follow_ups", api.evidence(self.source.tag))
        with self.assertRaisesRegex(ValueError, "Review SRC-01"):
            f.cite(self.posts, [self.source.tag])

    def test_missing_dirty_stale_or_restored_files_remove_the_hint(self):
        for files in (self.old, {**self.files, "a/model.py": "0"*40}, {"a/model.py": "d"*40}):
            self.inventory.return_value = files
            self.assertNotIn("FOLLOW-UP", self.cli())
            self.assertNotIn("follow_ups", self.evidence())
        self.inventory.return_value = {**self.files, "b/model.py": self.old["b/model.py"]}
        self.posts[self.reply.tag] = pinned(note("FIX-02", reply="SRC-01"), {"a/model.py": "d"*40})
        self.assertIn("(1/1 changed)", self.cli())

    def test_unrelated_partial_stale_extra_pins_mentions_and_local_attachments_do_not_qualify(self):
        msg = note("FIX-02", reply="SRC-01")
        self.attachments.return_value = {(msg.tag, msg.version): {
            name: ("0"*40, "1"*40, sha) for name, sha in self.current.items()}}
        for card in (msg, pinned(msg, {"other": "f"*40}), pinned(msg, {"a/model.py": "d"*40}),
                     pinned(msg, {**self.current, "other": "a"*40}),
                     pinned(note("FIX-02", "Lead", reply="SRC-01"), self.current),
                     pinned(append(note("FIX-02"), "See SRC-01"), self.current)):
            self.posts[card.tag] = card
            self.assertNotIn("FOLLOW-UP", self.cli())
            self.assertNotIn("follow_ups", self.evidence())

    def test_superseded_and_dependency_flagged_replies_stay_out(self):
        self.posts["STOP-03"] = note("STOP-03", "Superseded", reply="FIX-02")
        self.assertNotIn("FOLLOW-UP", self.cli())
        self.posts.pop("STOP-03")
        self.posts["FIX-02"] = relying(self.reply, self.source)
        result = self.evidence()
        self.assertNotIn("follow_ups", result)
        self.assertIn("recheck", result["downstream"][0])
        self.assertIn("1 downstream", self.cli())

    def test_multiple_current_replies_and_local_label(self):
        self.posts["CHECK-03"] = pinned(note("CHECK-03", reply="SRC-01"), self.current)
        self.local.return_value = {"CHECK-03"}
        out = self.cli()
        self.assertEqual(out.count("FOLLOW-UP"), 2)
        self.assertEqual(out.count("FOLLOW-UP LOCAL"), 1)
        rows = self.evidence()["follow_ups"]
        self.assertEqual([r["id"] for r in rows if r.get("local")], ["CHECK-03"])

    def test_unavailable_history_cannot_hide_the_original_warning(self):
        self.local.side_effect = ValueError("unavailable HEAD")
        with patch.object(f.board, "warning") as warning:
            text = self.cli()
        warning.assert_called_once()
        self.assertIn("RECHECK SRC-01", text)
        self.assertNotIn("FOLLOW-UP", text)
        self.assertTrue(text.endswith("0 downstream\n"))

    def test_attach_to_the_card_with_direct_drift_only(self):
        root = note("ROOT-03")
        self.posts["SRC-01"] = relying(self.source, root)
        self.posts[root.tag] = root
        self.source = root
        self.posts["VIA-04"] = relying(note("VIA-04"), self.posts["SRC-01"])
        self.posts["CHAT-05"] = pinned(note("CHAT-05", reply="VIA-04"), self.current)
        result = self.evidence()
        self.assertNotIn("follow_ups", result)
        source, via = result["downstream"]
        self.assertEqual(source["follow_ups"][0]["id"], "FIX-02")
        self.assertIn("recheck", via)
        self.assertNotIn("follow_ups", via)
        out = self.cli()
        self.assertLess(out.index("RECHECK SRC-01"), out.index("FOLLOW-UP"))
        self.assertLess(out.index("FOLLOW-UP"), out.index("RECHECK VIA-04"))
        self.assertIn("2 downstream", out)


if __name__ == "__main__":
    unittest.main()
