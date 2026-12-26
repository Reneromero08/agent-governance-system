"""FRAME: calibration. Blindness, independence and parity of both query audits."""
import ast
from hashlib import sha256
import json
from pathlib import Path

import pytest

from CAT_CAS._lib import compass_query_audit as core, compass_query_scores as scores
from CAT_CAS.tools import audit_compass_queries as audit


def test_independent_calculation_has_no_experiment_or_live_learner_imports():
    for module in (core, scores, audit):
        tree = ast.parse(Path(module.__file__).read_bytes())
        names = {item.module for item in ast.walk(tree) if isinstance(item, ast.ImportFrom)}
        names.update(alias.name for item in ast.walk(tree) if isinstance(item, ast.Import)
                     for alias in item.names)
        assert names <= {"argparse", "collections", "dataclasses", "functools", "hashlib",
                         "json", "numpy", "operator", "pathlib", "statistics", "compass_query_audit",
                         "CAT_CAS._lib.compass_paths", "CAT_CAS._lib.compass_query_audit", "CAT_CAS._lib.compass_query_scores"}


def test_window_discards_sixth_answer_and_ties_wrap_at_site_fifteen():
    left = frozenset(range(4))
    columns = [left] * 16
    columns[0] = columns[5] = frozenset({0})
    columns[1] = columns[6] = frozenset({0, 1})
    assert core.proposals(columns, [frozenset()] + [left] * 5, 0, 15) == (4, 0, 1)
    assert core.proposals(columns, [left, frozenset()], 0, 15) == (0, 15, 15)
    assert core.proposals(columns, [left], 0, 4) == (4, 5, 6)


@pytest.mark.parametrize("hits,sites", [
    (-1, "uuuuuuuu"), (2, "ucssusss"), (3, "ucssussc"),
    (4, "ucsccssc"), (5, "ucscccsc"),
])
def test_timing_modes(hits, sites):
    # Each result is the first letter of uniform, challenge or split.
    actual = "".join(core.objective(policy, hits, False, 3)[0] for policy in core.TIMING)
    assert actual == sites
    assert core.objective("coin", hits, True, 3) == ("uniform" if hits < 0 else "challenge")
    assert core.objective("late", hits, False, None) == ("challenge" if hits >= 5 else "uniform")


def test_observers_split_after_payment_and_preserve_prior_forecasts():
    state = core.State((1,) * 96 + (2,) * 16, 0, saved=10, hits=4, swapped=0)
    cols = [frozenset(range(48))] * 16
    states = [state] * 3
    choices, drafts = core.issue_batch(states, cols, 2, ("uniform",), False, None)
    assert len(drafts) == 1
    after = core.advance_batch(states, drafts, cols, [(2, 1), (2, 0), (2, 1)])
    assert choices[0] == choices[1] == choices[2]
    assert choices[0].log[2] == 4
    assert after[0] is after[2] and after[0] is not after[1]
    assert [s.hits for s in after] == [5, 0, 5]
    next_choices, _ = core.issue_batch(after, cols, 2, ("uniform",), False, None)
    assert next_choices[0].forecast != next_choices[1].forecast


def test_public_journal_rejects_missing_rows_wrong_site_and_nonbinary_bit():
    raw = (audit.COMPASS / "studies/memory/challenge_memory/observations.jsonl").read_bytes().splitlines()[:96]
    with pytest.raises(ValueError, match="number of panels"):
        core.blind(b"".join(raw), core.CHALLENGE, [1500])
    for field in (0, 1):
        lines = raw.copy()
        row = json.loads(lines[16])
        row[-1][0][field] = 17
        lines[16] = core.line(row).rstrip()
        with pytest.raises(ValueError, match="Invalid purchase"):
            core.blind(b"\n".join(lines), core.CHALLENGE, [1500])


def test_frozen_training_selection_and_altered_coin():
    training = json.loads((audit.COMPASS / "studies/memory/timing_inquiry/training.json").read_bytes())
    assert audit.selection(training) == (3, [2299, 12440])
    training["coin"][0] += 1
    with pytest.raises(ValueError, match="Training selection"):
        audit.selection(training)


def test_rejects_changed_hidden_pair_and_conflicting_pins():
    path = audit.COMPASS / "studies/memory/challenge_memory/records.jsonl"
    with pytest.raises(ValueError, match="Changed audit input"):
        audit.pinned(path, "0" * 64)
    row = json.loads(path.read_bytes().splitlines()[18])
    args = core.schedule(1500), 18, row, row["public"], row["q"], core.rules(row["public"])
    core.check_panel(*args)
    row["truth"][1] ^= 1
    with pytest.raises(ValueError, match="Panel mismatch"):
        core.check_panel(*args)


def test_randomized_control_requires_the_registered_coin():
    path = audit.COMPASS / "studies/memory/timing_inquiry/observations.jsonl"
    lines = path.read_bytes().splitlines()[:96]
    row = json.loads(lines[0])
    row[2] = not row[2]
    lines[0] = core.line(row).strip()
    with pytest.raises(ValueError, match="control coin"):
        core.blind(b"\n".join(lines), core.TIMING, [1700], 3, (2299, 12440))


def test_bad_forecast_commitment_stops_before_hidden_panels(monkeypatch):
    opened = []
    pinned = audit.pinned

    def observe(path, digest):
        opened.append(path.name)
        return pinned(path, digest)

    monkeypatch.setattr(audit, "pinned", observe)
    monkeypatch.setattr(audit, "blind", lambda *_: ([], "wrong", "wrong"))
    with pytest.raises(ValueError, match="Blind decisions"):
        audit.check("challenge_memory")
    assert opened == ["blind.json", "observations.jsonl"]


@pytest.mark.parametrize("case,queries,groups", [
    ("challenge_memory", 81920, 52), ("timing_inquiry", 163840, 48),
])
def test_sealed_actions_forecasts_scores_and_audit_receipts(case, queries, groups):
    receipt = audit.check(case)
    assert sha256(audit.encode(receipt)).hexdigest() == audit.CASES[case][3]
    assert receipt.get("queries", receipt.get("query_decisions")) == queries
    assert receipt.get("vectors", receipt.get("probability_vectors")) == queries * 2
    assert receipt["groups"] == groups
