"""No writes to real cards, views or agent checkpoints."""
import argparse
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import board_digest as digest, board_feed as feed
    from .test_board_markdown import note
else:
    import board_digest as digest
    import board_feed as feed
    from test_board_markdown import note


class Watcher(unittest.TestCase):
    def test_filename_notice_uses_the_guarded_handoff_writer(self):
        for name in digest.LISTING_NOTICES:
            self.assertRegex(name, r"^CORRECTION-[A-Z0-9_-]+\.txt$")
        name = next(iter(digest.LISTING_NOTICES))
        with patch.object(feed, "check_ignored") as guard, patch.object(feed, "publish") as write:
            feed.publish_companion("notice", name)
            path = feed.board.CARDS / name
            guard.assert_any_call(path)
            write.assert_called_once_with(path, "notice", feed.signature_for(name),
                                          pending=feed.TARGET.with_name(".companion-next"))
        with patch.object(feed, "check_ignored", side_effect=ValueError("tracked")), \
                patch.object(feed, "publish") as write, patch.object(feed.sys, "stderr"):
            feed.publish_companion("notice", name)
            write.assert_not_called()

    def test_notice_refresh_checks_handoffs_and_leaves_foreign_contents_alone(self):
        name = next(iter(digest.LISTING_NOTICES))
        with patch.object(feed.board, "CARDS") as cards:
            path = cards.__truediv__.return_value
            path.is_symlink.return_value = False
            path.is_file.return_value = True
            path.read_bytes.return_value = b"foreign contents"
            self.assertEqual(list(feed.stale_views({name: "notice"})), [name])
            cards.__truediv__.assert_called_with(name)
            path.read_text.return_value = "foreign contents"
            with self.assertRaises(ValueError):
                feed.publish(path, "notice", feed.signature_for(name))
            path.open.assert_not_called()

    def test_card_edit_or_removal_changes_state_but_companion_is_not_input(self):
        with patch.object(feed.board, "CARDS") as folder, patch.object(feed, "reference", return_value="rev"):
            folder.is_symlink.return_value = False
            card, companion, latest = Mock(), Mock(), Mock()
            card.name, companion.name = "EXAMPLE-01.md", feed.board.COMPANION
            latest.name = feed.board.LATEST
            folder.glob.return_value = [card, companion, latest]
            card.lstat.return_value.st_mtime_ns = 100
            original = feed.source_state()
            companion.lstat.assert_not_called()
            latest.lstat.assert_not_called()
            card.lstat.return_value.st_mtime_ns = 101
            self.assertNotEqual(original, feed.source_state())
            folder.glob.return_value = []
            self.assertNotEqual(original, feed.source_state())

    def test_abandoned_pending_file_is_preserved(self):
        with patch.object(feed, "TARGET") as target, patch.object(feed.os, "replace") as replace, \
                patch.object(feed.os, "fsync"), patch.object(feed, "check_ignored") as guard:
            target.is_symlink.return_value = target.exists.return_value = False
            pending = target.with_name.return_value
            pending.exists.return_value = True
            alternate = pending.with_name.return_value
            feed.publish(target, "new")
            pending.open.assert_not_called()
            guard.assert_called_once_with(alternate)
            alternate.open.assert_called_once_with("x", encoding="utf-8")
            replace.assert_called_once_with(alternate, target)

    def test_quiet_watch_repairs_stale_output_then_recovers_missed_input(self):
        files = {"FEED.md": "before", feed.board.COMPANION: "old"}
        updated = {"FEED.md": "after", feed.board.COMPANION: "new"}
        with patch.object(feed.board, "markdown_mode", return_value=True), \
                patch.object(feed, "source_state", side_effect=[1, 1, 1, 2]), \
                patch.object(feed, "digest", side_effect=[(files, {}, {}, []), (updated, {}, {}, [])]) as render, \
                patch.object(feed, "stale_views", side_effect=[[], ["FEED.md"]]), \
                patch.object(feed, "check_path"), patch.object(feed, "publish") as write, \
                patch.object(feed, "publish_companion") as companion, \
                patch.object(feed, "heartbeat") as pulse, patch.object(feed.sys, "stderr"):
            feed.refresh([True, False, False, False], True)
        self.assertEqual(render.call_count, 2)
        self.assertEqual([c.args[1] for c in write.call_args_list], ["before", "before", "after"])
        self.assertEqual([c.args[0] for c in companion.call_args_list], ["old", "old", "new"])
        self.assertEqual(pulse.call_count, 4)

    def test_output_check_catches_missing_and_changed_files(self):
        files = {"FEED.md": "current", "NOW.md": "ok", feed.board.COMPANION: "expected",
                 feed.board.LATEST: "peers"}
        with patch.object(feed, "TARGET") as target, patch.object(feed.board, "CARDS") as cards:
            current, missing, changed = Mock(), Mock(), Mock()
            for path in (current, missing, changed):
                path.is_symlink.return_value = False
            missing.is_file.return_value = False
            current.read_bytes.return_value = b"current"
            changed.read_bytes.return_value = b"modified"
            target.with_name.side_effect = [current, missing]
            cards.__truediv__.return_value = changed
            self.assertEqual(list(feed.stale_views(files)), ["NOW.md", feed.board.COMPANION,
                                                             feed.board.LATEST])
            cards.__truediv__.assert_called_with(feed.board.LATEST)

    def test_watcher_stops_on_mode_switch(self):
        with patch.object(feed.board, "markdown_mode", return_value=False), \
                patch.object(feed, "digest") as render:
            feed.refresh([True], True)
            render.assert_not_called()

    def test_timeout_checks_even_without_events(self):
        with patch.object(feed.ctypes, "CDLL") as libc, patch.object(feed.os, "close"), \
                patch.object(feed.select, "select", return_value=([], [], [])):
            libc.return_value.inotify_init1.return_value = 123
            stream = feed.changes({})
            self.assertTrue(next(stream))
            self.assertFalse(next(stream))
            stream.close()

    def test_generated_markdown_events_do_not_trigger_another_refresh(self):
        def moved(name):
            raw = name.encode() + b"\0"
            return feed.struct.pack("iIII", 3, 0x0080, 0, len(raw)) + raw

        generated = b"".join(moved(name) for name in feed.board.GENERATED_MARKDOWN)
        with patch.object(feed.ctypes, "CDLL") as libc, patch.object(feed.os, "close"), \
                patch.object(feed.os, "read", side_effect=[generated, moved("ADA-01.md")]), \
                patch.object(feed.select, "select", side_effect=[([123], [], []), ([], [], []),
                                                                ([123], [], [])]):
            libc.return_value.inotify_init1.return_value = 123
            libc.return_value.inotify_add_watch.return_value = 3
            stream = feed.changes({feed.board.CARDS: None})
            self.assertTrue(next(stream))
            self.assertFalse(next(stream))
            self.assertTrue(next(stream))
            stream.close()


class Digest(unittest.TestCase):
    def setUp(self):
        self.a = note("ADA-20261215120000", "Ada", "Old question", "Request")
        self.b = note("BEN-20261215120500", "Ben", "**Reply to** " + self.a.tag, "Done")
        self.c = note("CAL-20261215120600", "Cal", "**Reply to** " + self.a.tag, "Lead")
        self.cards = {m.tag: m for m in (self.c, self.b, self.a)}

    def test_latest_matches_feed_peers_without_card_bodies(self):
        older = note("ADA-20261215110000", "Ada", "Only in the original")
        cards = [self.c, self.b, self.a, older]
        text = digest.board.merge("", [m.body for m in cards])
        shared = {self.a.body, self.b.body}
        full, latest = feed.render_pair(text, shared, "sha", ["Draft warning"],
                                        sources={m.tag for m in cards})
        peers = [digest.handoff_links(s) for s in full.splitlines() if s.startswith("Peer ·")]
        self.assertEqual([s for s in latest.splitlines() if s.startswith("Peer ·")], peers)
        self.assertIn("In `_refactor/handoffs/` list cards with `ls -t -- *-[0-9]*.md`", latest)
        self.assertIn("rg -F '| ID ' FOLLOW_UPS.md", latest)
        self.assertEqual(len(peers), 3)
        self.assertIn(f"[{self.c.tag}]({self.c.tag}.md) · LOCAL", latest)
        self.assertIn(f"[{self.a.tag}]({self.a.tag}.md) · SHARED", latest)
        self.assertIn(f"[Done]({self.b.tag}.md)", latest)
        self.assertIn(f"[2 follow-ups](../.board-local/RELATIONS.md#replies-to-{self.a.tag.lower()})", latest)
        self.assertIn("Draft warning", latest)
        self.assertNotIn(older.tag, latest)
        self.assertNotIn("Repeat the measurement", latest)
        self.assertFalse(list(digest.board.posts(latest)))
        self.assertIn("Only in the original", full)

    def test_latest_keeps_published_correction_when_both_authors_move_on(self):
        notice = note("BEN-20261215120500", "Ben", f"**Corrects** {self.a.tag}")
        newer = [note("ADA-20261215123000", "Ada"), note("BEN-20261215122000", "Ben")]
        cards = [*newer, notice, self.a]
        text = digest.board.merge("", [m.body for m in cards])
        shared = {m.body for m in cards}
        sources = {m.tag for m in cards}
        latest = feed.render_pair(text, shared, "sha", sources=sources)[1]
        correction, = [s for s in latest.splitlines() if s.startswith("Correction ·")]
        for m in (notice, self.a):
            self.assertIn(f"[{m.tag}]({m.tag}.md)", correction)
            draft = feed.render_pair(text, shared - {m.body}, "sha", sources=sources)[1]
            self.assertNotIn("Correction ·", draft)
        self.assertLess(latest.index("Correction ·"), latest.index("Peer ·"))

    def test_listing_requires_reviewed_text_and_both_committed_backlinks(self):
        a, b = self.a.tag, self.b.tag
        tag = "TEAM-20261215122000"
        notice = note(tag, "Team", f"**Corrects** {a} {b}")
        name = "CORRECTION-SAMPLE.txt"
        pins = {a: self.a.version, b: self.b.version}

        def render(*cards, draft=None):
            messages = {m.tag: m for m in cards}
            shared = {m.body for m in cards if m.tag != draft}
            return digest.views(messages, shared, None, {}, set(messages))[0][name]

        with patch.dict(digest.LISTING_NOTICES, {name: (tag, notice.version, pins)}, clear=True):
            lines = render(notice, self.a, self.b)
            self.assertEqual(lines[0], notice.headline)
            for key in (tag, a, b):
                self.assertIn(f"[{key}]({key}.md)", "\n".join(lines))
                self.assertFalse(render(notice, self.a, self.b, draft=key))
            self.assertFalse(render(notice, self.a))
            self.assertFalse(render(notice, note(a, "Ada", "Changed"), self.b))
            self.assertFalse(render(note(tag, "Other", f"**Corrects** {a} {b}"), self.a, self.b))
            self.assertFalse(render(self.a, self.b))

    def test_one_thread_keeps_forks_states_and_sources(self):
        views, versions, rows = digest.views(self.cards, {self.a.body, self.b.body},
                                            {self.a.body}, {}, set(self.cards))
        self.assertEqual([v[1] for v in versions.values()], ["LOCAL", "COMMITTED", "PUBLISHED"])
        self.assertEqual(len([l for l in views["THREADS.md"] if l.startswith("- ")]), 1)
        now = "\n".join(views["NOW.md"])
        self.assertIn("Request", now)
        self.assertIn("Done", now)
        self.assertNotIn("Old question", now)
        history = "\n".join(views["HISTORY.md"])
        for tag, card in self.cards.items():
            self.assertIn(tag + ".md", history)
            self.assertIn(card.version, history)
            self.assertNotIn(card.version, rows[tag])

    def test_direct_followups_reachable_from_original_headline(self):
        audit = note("AUDIT-20261215120900", "Di",
                     f"**Reply to** {self.a.tag}\n**Cost correction.** Count both passes.")
        cards = {**self.cards, audit.tag: audit}
        bodies = [m.body for m in cards.values()]
        shared = set(bodies) - {self.c.body}
        view = feed.render(digest.board.merge("", bodies), shared, "sha",
                           history={self.a.tag}, sources=set(cards))
        line = next(l for l in view.splitlines() if l.startswith("## " + self.a.title))
        self.assertIn(f"[3 follow-ups](RELATIONS.md#replies-to-{self.a.tag.lower()})", line)
        self.assertIn(f"[Done](../handoffs/{self.b.tag}.md)", line)
        self.assertIn(f"[Cost correction](../handoffs/{audit.tag}.md)", line)
        views, versions, _ = digest.views(cards, shared, None, {}, set(cards))
        group = "\n".join(views["RELATIONS.md"]).split("### Replies to " + self.a.tag)[1]
        for tag in set(cards) - {self.a.tag}:
            self.assertEqual(group.count(f"../handoffs/{tag}.md"), 1)
        self.assertIn("LOCAL", group)
        self.assertEqual(versions[self.a.tag][0], self.a.version)
        companion = "\n".join(views[digest.board.COMPANION])
        line = next(l for l in companion.splitlines() if l.startswith("## Update · " + self.a.title))
        self.assertIn(f"[Cost correction]({audit.tag}.md)", line)
        self.assertIn(f"[3 follow-ups](../.board-local/RELATIONS.md#replies-to-{self.a.tag.lower()})", line)
        self.assertIn(f"[Original]({self.a.tag}.md)", line)
        self.assertNotIn("Count both passes", companion)
        self.assertEqual(list(digest.board.posts(companion)), [])

    def test_attribution_notice_reaches_both_originals_without_rethreading(self):
        a, b, other = self.a.tag, self.b.tag, self.c.tag
        draft = note("TEAM-20261215122000", "Team",
                     f"**Finding** Our cards `{a}` and `{b}`. Compare `{other}`.\n"
                     f"**Evidence:** [{a}]({a}.md) and [{b}]({b}.md)\n"
                     f"**Limits:** See [{other}]({other}.md)")
        body = draft.body.replace(draft.headline, "Attribution correction: our two cards")
        notice = digest.board.Message(*next(digest.board.posts(body)))
        cards = {notice.tag: notice, **self.cards}
        shared = {m.body for m in cards.values()}
        text = digest.board.merge("", [m.body for m in cards.values()])
        rendered = feed.render(text, shared, "sha", history={b}, sources=set(cards))
        views, versions, rows = digest.views(cards, shared, None, {}, set(cards))
        link = f"[Attribution correction · {notice.tag}](../handoffs/{notice.tag}.md)"
        for tag in (a, b):
            heading, _, opening = rendered.split("## " + cards[tag].title)[1].splitlines()[:3]
            self.assertIn(link, heading)
            self.assertIn(f"{link} · [Open card](../handoffs/{tag}.md)", opening)
            self.assertIn(link, rows[tag])
            self.assertEqual(versions[tag][0], cards[tag].version)
            line = next(l for l in views[digest.board.COMPANION] if cards[tag].title in l)
            self.assertIn(link.replace("../handoffs/", ""), line)
        self.assertIn("2 follow-ups", rows[a])
        self.assertNotIn(link, rows[other])
        self.assertNotIn(link, rows[notice.tag])
        self.assertEqual("\n".join(views["RELATIONS.md"]).count("→ correction notice →"), 2)
        self.assertFalse(digest.correction_notices(cards, shared - {body}, set(cards), ()))
        self.assertFalse(digest.correction_notices(cards, shared, set(cards), {notice.tag}))
        self.assertFalse(digest.correction_notices({draft.tag: draft, **self.cards},
                                                  shared | {draft.body}, set(cards), ()))

    def test_downstream_correction_follows_only_the_committed_reply_branch(self):
        target = note("DI-20261215130000", "Di", f"**Reply to** {self.b.tag}")
        fix = note("ELI-20261215131000", "Eli", f"**Corrects** {target.tag}")
        cards = {fix.tag: fix, target.tag: target, **self.cards}
        shared = {m.body for m in cards.values()}
        sources = set(cards)
        views, versions, rows = digest.views(cards, shared, None, {}, sources)
        text = digest.board.merge("", [card.body for card in cards.values()])
        full, latest = feed.render_pair(text, shared, "sha", sources=sources)
        hint = f"[Correction to follow-up {target.tag}](../handoffs/{fix.tag}.md)"
        deeper = f"[Correction in replies](RELATIONS.md#corrections-to-{target.tag.lower()})"
        for original, link in ((self.a, deeper), (self.b, hint)):
            self.assertIn(link, rows[original.tag])
            self.assertIn(link, next(s for s in full.splitlines() if s.startswith("## " + original.title)))
            line = next(s for s in views[digest.board.COMPANION] if original.title in s)
            self.assertIn(digest.handoff_links(link), line)
            self.assertEqual(versions[original.tag][0], original.version)
        group = "\n".join(views["RELATIONS.md"]).split("### Corrections to " + target.tag)[1].split("###")[0]
        self.assertIn(f"../handoffs/{fix.tag}.md", group)
        self.assertIn(f"../handoffs/{target.tag}.md", group)
        self.assertIn(f"[Full thread](../.board-local/HISTORY.md#{self.a.tag.lower()})",
                      "\n".join(views[digest.board.COMPANION]))
        self.assertIn(digest.handoff_links(hint), latest)
        self.assertIn(f"Correction notice · {fix.tag}", rows[target.tag])
        self.assertNotIn(deeper, rows[self.c.tag])
        self.assertNotIn(hint, rows[self.c.tag])
        self.assertNotIn(hint, rows[fix.tag])
        for omitted in (self.a, self.b, target, fix):
            for bodies, archive in ((shared - {omitted.body}, ()), (shared, {omitted.tag})):
                tips, _, notices = digest.navigation(cards, bodies, sources, archive)
                self.assertNotIn(deeper, tips.get(self.a.tag, ""))
                self.assertNotIn(self.a.tag, notices)

    def test_unresolved_local_reply_does_not_spread_a_correction(self):
        reply = note("BEN-20261215130000", "Ben",
                     f"**Local reply to** {self.a.tag}@" + "0" * 64)
        fix = note("CAL-20261215131000", "Cal", f"**Corrects** {reply.tag}")
        cards = {m.tag: m for m in (self.a, reply, fix)}
        tips, _, _ = digest.navigation(cards, {m.body for m in cards.values()}, set(cards))
        self.assertIn("Correction notice", tips[reply.tag])
        self.assertNotIn(self.a.tag, tips)

    def test_explicit_corrections_exclude_drafts_archives_and_incidental_mentions(self):
        a, b, other = self.a.tag, self.b.tag, self.c.tag
        tag = "TEAM-20261215122000"
        def targets(field, exclude=(), archived=()):
            card = note(tag, "Team", f"{field}\n**Finding** Compare {other}.")
            cards = {tag: card, **self.cards}
            shared = {m.body for k, m in cards.items() if k not in exclude}
            return set(digest.correction_notices(cards, shared, set(cards), archived))

        field = f"**Corrects** {a} {b} {tag} UNKNOWN-20261215123000"
        self.assertEqual(targets(field), {a, b})
        self.assertEqual(targets(field, exclude={a}), {b})
        self.assertEqual(targets(field, archived={b}), {a})
        self.assertFalse(targets(field + " unrelated"))
        self.assertFalse(targets(field + "\n" + field))

    def test_companion_collision_does_not_stop_feed_or_touch_existing_file(self):
        with patch.object(feed, "check_ignored", side_effect=ValueError("tracked")), \
                patch.object(feed, "publish") as publish, patch.object(feed.sys, "stderr"):
            feed.publish_companion("generated")
            publish.assert_not_called()

    def test_companion_is_not_a_card_or_a_source_for_navigation(self):
        with patch.object(digest.board.CARDS.__class__, "glob",
                          return_value=[digest.board.CARDS / name for name in digest.board.GENERATED_MARKDOWN]), \
                patch.object(digest.board.BOARD.__class__, "read_text", return_value="") as read:
            self.assertFalse(digest.board.read(strict=True).strip())
            read.assert_called_once()

    def test_paused_workflow_warning_spares_validation(self):
        for command in ("impact ID", "identity Ada", "--lane sample", "--check", "--check-staged", "preflight"):
            body = note("BOARD-20261215120500", "Ben").body.replace(
                "Repeat the measurement.", f"Run `python3 -B _refactor/board.py {command}`")
            with patch.object(digest.board, "markdown_mode", return_value=True):
                line = next(l for l in feed.render(body, {body}, "sha").splitlines() if l.startswith("## "))
            self.assertEqual("Historical CLI advice" in line, command not in ("--check", "--check-staged", "preflight"))

    def test_changed_local_link_stays_separate(self):
        msg = note("BEN-20261215120700", "Ben", f"**Local reply to** {self.a.tag}@" + "0"*64)
        msgs = {self.a.tag: self.a, msg.tag: msg}
        with patch.object(digest.board_verify, "_local_rows", return_value={}):
            flags = digest.review(msgs)
        views, versions, _ = digest.views(msgs, {self.a.body}, None, flags, set())
        self.assertNotIn("follow-up", "\n".join(views["HISTORY.md"]))
        self.assertNotIn(self.a.tag, "\n".join(views[digest.board.COMPANION]))
        self.assertEqual(versions[self.a.tag][1], "SHARED")
        self.assertIn("local link unavailable", versions[msg.tag][2])
        self.assertEqual(sum(l.startswith("- ") for l in views["THREADS.md"]), 2)

    def test_delta_does_not_consume_a_checkpoint(self):
        before = {"a": ["v", "LOCAL"], "b": ["v", "LOCAL"], "gone": []}
        after = {"a": ["v", "LOCAL"], "b": ["v", "COMMITTED"], "new": []}
        for _ in range(2):
            result = list(feed.changes_since(before, after, {k: k for k in after}))
            self.assertEqual(result[:2], ["b", "new"])
            self.assertIn("gone", result[2])
        self.assertEqual(list(feed.changes_since(after, after, {})), [])

    def test_checkpoint_names_cannot_escape(self):
        for name in ["", "../FEED", "/path", ".feed-next", "a"*65]:
            with self.assertRaises(argparse.ArgumentTypeError):
                feed.checkpoint_name(name)

    def test_full_headline_and_cross_thread_relations_survive_compaction(self):
        from dataclasses import replace
        long = replace(self.c, title="2026-12-15 | " + self.c.tag + " · " + "x" * 130 + " deep link")
        msg = note("DEE-20261215121000", "Dee",
                   f"**Depends on** {self.a.tag}@{self.a.version}\nSee {self.b.tag} for the decision.")
        cards = {**self.cards, long.tag: long, msg.tag: msg}
        views, _, _ = digest.views(cards, set(), None, {}, set(cards))
        self.assertIn("deep link", "\n".join(views["HISTORY.md"]))
        self.assertNotIn("deep link", "\n".join(views["NOW.md"]))
        for source, kind, target in digest.relations(cards):
            self.assertTrue(any(source in row and target in row and kind in row
                                for row in views["RELATIONS.md"]))
        self.assertIn((msg.tag, "depends", self.a.tag), list(digest.relations(cards)))
        self.assertIn((msg.tag, "mentions", self.b.tag), list(digest.relations(cards)))

    def test_trailing_newline_pin_is_findable_but_still_fails_validation(self):
        import hashlib
        version = hashlib.sha256((self.a.body + "\n").encode()).hexdigest()
        reply = note(self.b.tag, "Ben", f"**Local reply to** {self.a.tag}@{version}")
        cards = {self.a.tag: self.a, reply.tag: reply}
        self.assertFalse(reply.conversation_parent(cards))
        self.assertEqual(list(digest.relations(cards)), [
            (reply.tag, "local reply (trailing LF, review)", self.a.tag)])

    def test_private_notes_require_exact_card_version_and_intact_inventory(self):
        import hashlib
        import json
        from unittest.mock import Mock
        path = Mock()
        path.is_symlink.return_value = path.parent.is_symlink.return_value = False
        records = {self.a.tag: {"version": self.a.version, "role": "source only", "files": []}}
        data = {"version": 1, "records": records,
                "checksum": hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()}
        path.read_text.return_value = json.dumps(data)
        self.assertEqual(digest.source_review(self.cards, path)[self.a.tag], "source only")
        changed = {self.a.tag: note(self.a.tag, "Ada", "new")}
        self.assertIn("outdated", digest.source_review(changed, path)[self.a.tag])
        data["checksum"] = "bad"
        path.read_text.return_value = json.dumps(data)
        with self.assertRaises(ValueError):
            digest.source_review(self.cards, path)

    def test_archived_source_is_searchable_but_not_current(self):
        tag = self.c.tag
        views, versions, rows = digest.views(self.cards, set(), set(), {}, set(self.cards),
                                              archived={tag})
        self.assertEqual(versions[tag][1], "ARCHIVED")
        self.assertIn("../.board-archive/" + tag + ".md", rows[tag])
        for name in ("HISTORY.md", "RELATIONS.md"):
            self.assertIn(tag, "\n".join(views[name]))
        self.assertNotIn(tag, "\n".join(views["NOW.md"]))
