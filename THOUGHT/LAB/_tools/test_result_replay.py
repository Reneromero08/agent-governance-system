from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from _tools import result_replay as replay


def test_all_versions_are_pinned_and_read_only():
    with patch.object(Path, "write_text", side_effect=AssertionError):
        rows = list(replay.records())
        assert [len(r.expected()) for r in rows[:8]] == [3, 3, 4, 3, 4, 3, 4, 4]
        assert [len(r.expected()) for r in rows[8:11]] == [4, 4, 4]
        assert [len(r.expected()["witnesses"]) for r in rows[11:]] == [4, 5, 6, 6]
        assert len({r.path for r in rows[11:]}) == 1
        assert len({r.sha for r in rows[11:]}) == 4
        assert len(rows) == 15
        assert all("changed" in edge["kind"] for edge in list(replay.links({}))[:11])
        files = {p: s for r in rows[:11] for p, s in ((r.path, r.sha), r.proof)}
        assert [e["kind"] for e in list(replay.links(files))[:11]] == [
            f"qcat-{n} pinned" for n in range(1, 12)]


def test_partial_swapped_and_changed_evidence_fail():
    rows = list(replay.records())
    first = rows[0]
    with pytest.raises(ValueError):
        replay.compare(first, lambda: {})
    with pytest.raises(ValueError):
        replay.compare(rows[-1], rows[-2].expected)
    with pytest.raises(ValueError):
        replace(first, sha="0" * 64).expected()
    with pytest.raises(ValueError):
        replace(rows[-1], key=rows[-2].key).expected()
    with pytest.raises(SystemExit):
        replay.main(["--compare", first.key, "--candidate", first.path])


def test_recheck_after_computation():
    r = Mock(key="example")
    r.expected.side_effect = [{"a": 1}, {"a": True}]
    with pytest.raises(ValueError):
        replay.compare(r, lambda: {"a": 1})
