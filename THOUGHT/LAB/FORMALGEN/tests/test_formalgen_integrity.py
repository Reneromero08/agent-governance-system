"""Exact measurements, sealed JSON and cross-directory Git index regressions."""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cli
from formalgen import NumericalTestSpec, audit_evidence_file, certify_mechanism_with_evidence, find_lean_binary
from formalgen.pipeline import run_numerical_test

FORMULA = ROOT.parent / "FORMULA/active/v2_3"
Q25 = FORMULA / "q25_sigma/q25_sigma.mechanism.json"
Q07 = FORMULA / "q07_multiscale/q07_multiscale.mechanism.json"
PARENT = Q25.parent / "results/evidence_q25.json"
CHILD = Q07.parent / "results/evidence_q07.json"
LIVE = pytest.mark.skipif(not find_lean_binary(), reason="requires the live Lean kernel")


def measure(actual, predicted, tol=0):
    return run_numerical_test(NumericalTestSpec("count", "count comparison", lambda: actual, predicted, tol))


@pytest.mark.parametrize("expected,actual", [
    (2**53, 2**53 + 1), (2**53 + 1, 2**53), (float(2**53), 2**53 + 1),
    (-2**53, -2**53 - 1), (10**24 + 1, 10**24 + 2),
])
def test_large_integer_comparison_preserves_the_measured_difference(expected, actual):
    row = measure(actual, expected)
    assert not row["passed"] and row["relative_error"] > 0
    assert row["actual"] == actual and row["predicted"] == expected
    assert not measure(actual, expected, 1e-30)["passed"]
    assert measure(actual, expected, 1e-12)["passed"]


def test_invalid_or_lossy_measurements_do_not_create_bad_json():
    for row in (measure(Decimal("1.00000000000000001"), 1),
                measure(Fraction(10**18 + 1, 10**18), 1),
                measure(1, float("nan")), measure(float("inf"), 0),
                measure(0, 0, float("inf")), measure(1e308, -1e308)):
        assert not row["passed"] and row["error"]
        json.dumps(row, allow_nan=False)


def test_extended_precision_cannot_round_into_a_pass():
    np = pytest.importorskip("numpy")
    value = np.longdouble("1.00000000000000001")
    if value != 1:
        assert not measure(value, 1)["passed"]
    assert not measure(np.uint64(2**53 + 1), 2**53)["passed"]
    assert measure(np.float32(0.5), 0.5)["passed"]


@pytest.mark.parametrize("count", [Decimal("1e23"), Fraction(10**23)])
def test_exact_whole_number_that_round_trips_as_float_text(count):
    rounded = int(float(count))
    assert rounded != count
    for actual, predicted in ((count, rounded), (rounded, count)):
        row = measure(actual, predicted)
        assert not row["passed"] and row["relative_error"] > 0
        assert row["actual"] == actual and row["predicted"] == predicted
    assert measure(count, 10**23)["passed"]


def test_out_of_range_integer_returns_a_serializable_failure():
    limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
    if limit:
        row = measure(10**limit, 1)
        assert not row["passed"] and row["error"]
        json.dumps(row, allow_nan=False)


@LIVE
def test_exact_integer_survives_sealing_and_replay():
    count = 2**53 + 1
    spec = NumericalTestSpec("count", "exact count", lambda: count, count, 0)
    sealed = certify_mechanism_with_evidence(Q25, {"count": count}, numerical_tests=(spec,))
    row = sealed["formalgen_certification"]["numerical_results"][0]
    assert row["actual"] == row["predicted"] == count
    assert not audit_evidence_file(PARENT, read=lambda p: json.dumps(sealed) if p == PARENT else p.read_text())
    mismatch = NumericalTestSpec("count", "exact count", lambda: count, count - 1, 0)
    with pytest.raises(RuntimeError, match="rejected"):
        certify_mechanism_with_evidence(Q25, {"count": count}, numerical_tests=(mismatch,))


@pytest.mark.parametrize("damage", ["payload", "measurement", "metadata"])
def test_evidence_rejects_lossy_numbers_and_uncommitted_metadata(damage):
    raw = PARENT.read_text()
    if damage == "metadata":
        doc = json.loads(raw)
        doc["formalgen_certification"]["numerical_status"] = "failed"
        changed = json.dumps(doc)
    else:
        key = "known_answer_m00_p_hat" if damage == "payload" else "actual"
        changed = raw.replace(f'"{key}": 1.0,', f'"{key}": 1.00000000000000001,', 1)
    assert changed != raw
    assert audit_evidence_file(PARENT, read=lambda p: changed if p == PARENT else p.read_text())
    assert not audit_evidence_file(PARENT)


@pytest.fixture
def staged_pair(monkeypatch):
    """Use real receipts but simulate the snapshot without changing the shared index."""
    root = cli.repo_root()
    files = {p: p.read_text() for p in (Q25, Q07, PARENT, CHILD)}

    def read(path):
        if path not in files:
            raise FileNotFoundError(path)
        return files[path]

    def check(*paths):
        names = [p.relative_to(root).as_posix() for p in paths]
        monkeypatch.setattr(cli, "staged_paths", lambda _: names)
        monkeypatch.setattr(cli, "_index_snapshot", lambda _: (files, read))
        return cli.run_check([], changed=True, skip_corpus=True)

    return files, check


@LIVE
def test_staged_parent_change_requires_relinking_the_unchanged_child(staged_pair):
    files, check = staged_pair
    assert check(PARENT)[0] == check(CHILD)[0] == 0
    parent = certify_mechanism_with_evidence(Q25, {"run": 2})
    files[PARENT] = json.dumps(parent)
    code, report = check(PARENT)
    assert code == 1 and any(CHILD.name in error and "upstream" in error for error in report["failures"])
    files[CHILD] = json.dumps(certify_mechanism_with_evidence(
        Q07, {"run": 2}, upstream_receipt_hash=parent["receipt"]["receipt_hash"]))
    assert check(PARENT, CHILD)[0] == 0


def test_staged_child_requires_verified_parent_in_index(staged_pair):
    files, check = staged_pair
    files[PARENT] = json.dumps({**json.loads(files[PARENT]), "unsealed": True})
    assert check(CHILD)[0] == 1
    files.pop(PARENT)
    code, report = check(CHILD)
    assert code == 1 and any("upstream" in error for error in report["failures"])


def test_parent_removal_or_rename_checks_remaining_links(staged_pair):
    files, check = staged_pair
    original = files.pop(PARENT)
    code, report = check(PARENT)
    assert code == 1 and any(CHILD.name in error for error in report["failures"])
    moved = PARENT.with_name("evidence_renamed.json")
    files[moved] = original
    assert check(PARENT, moved)[0] == 0
    files.pop(moved)
    files.pop(Q25)
    assert check(moved, Q25)[0] == 1
    files.pop(CHILD)
    assert check(moved, Q25, CHILD)[0] == 0


def test_staged_paths_include_both_names_on_rename(monkeypatch):
    def diff(argv, **options):
        assert "--no-renames" in argv and "--cached" in argv
        assert not any(arg.startswith("--diff-filter=") and "D" not in arg for arg in argv)
        return SimpleNamespace(returncode=0, stdout="old name.json\0new name.json\0")

    monkeypatch.setattr(cli.subprocess, "run", diff)
    assert cli.staged_paths(ROOT) == ["old name.json", "new name.json"]


@LIVE
@pytest.mark.parametrize("case", ["identical", "conflicting", "moved", "archived"])
def test_staged_ids_use_the_active_index(monkeypatch, case):
    root = cli.repo_root()
    target = ROOT / "corpus/examples/q25_review.mechanism.json"
    record = json.loads(Q25.read_bytes())
    files = {}
    changed = [target]
    if case == "moved":
        changed.append(Q25)
        record["title"] += " (moved and updated)"
    else:
        other = dict(record)
        if case != "identical":
            other["title"] += " (different indexed record)"
        source = Q25.parent / "_archive" / Q25.name if case == "archived" else Q25
        files[source] = json.dumps(other, indent=2)
    files[target] = json.dumps(record, sort_keys=True)
    monkeypatch.setattr(cli, "staged_paths", lambda _: [p.relative_to(root).as_posix() for p in changed])
    monkeypatch.setattr(cli, "_index_snapshot", lambda _: (files, files.__getitem__))
    code, report = cli.run_check([], changed=True, skip_corpus=True, require_equations=True)
    if case == "conflicting":
        # The unchanged index blob can differ from the original working file.
        assert code == 1 and report["record_equations"]["gaps"] == ["q25_sigma"]
        assert any("conflicting records for q25_sigma" in msg for msg in report["failures"])
    else:
        assert code == 0 and report["record_equations"]["verified"] == 1
        assert [row["path"] for row in report["staged_mechanisms"]] == [target.relative_to(root).as_posix()]


def test_shared_script_triggers_only_owners_with_matching_evidence():
    root = cli.repo_root()
    script = cli.COMPASS_ROOT + "self_expanding_compass/geometry.py"
    study = (root / script).parent / "learned_coordinates"
    first = study / "evidence_eigen_absolute_edit.json"
    second = study / "discovery/evidence_compass_discovery.json"
    files = {path: path.read_bytes() for path in (first, second)}
    hashes = cli._compass_hashes(cli._PINS)

    def owners():
        return set(cli._compass_dependents(root, files, files.__getitem__, {script}, hashes))

    assert owners() == {(script, first.parent), (script, second.parent)}
    files[second] += b" "
    assert owners() == {(script, first.parent)}


@LIVE
@pytest.mark.parametrize("change,expected", [
    ("add", None),
    ("remove", "Removed Compass pin"),
    ("record_sha256", "mismatched staged Compass record"),
    ("evidence_sha256", "Changed Compass artifact: evidence_span.json"),
    ("orphan", "mismatched staged Compass record: nonexistent"),
    ("retire", None),
    ("stale", "Missing staged Compass artifact"),
    ("stale_reformatted", "Missing staged Compass artifact"),
])
def test_manifest_changes_bind_the_indexed_records(monkeypatch, change, expected):
    root = cli.repo_root()
    manifest = root / cli.COMPASS_MANIFEST
    source = "studies/inquiry/active_inquiry/Inquiry.lean"
    proof = root / cli.COMPASS_ROOT / source
    pins = {source: json.loads(manifest.read_bytes())[source]}
    previous = {} if change == "add" else deepcopy(pins)
    files = {proof: proof.read_text()}
    models = pins[source]["models"]
    for mid, pin in models.items():
        for path in (proof.with_name(pin["evidence"]), proof.with_name(mid + ".mechanism.json")):
            files[path] = path.read_text()
    changed = [cli.COMPASS_MANIFEST]
    if change in {"retire", "stale", "stale_reformatted"}:
        if change == "stale":
            changed.clear()
        for name in ("inquiry_separates.mechanism.json", "evidence_separates.json"):
            path = proof.with_name(name)
            files.pop(path)
            changed.append(path.relative_to(root).as_posix())
        if change == "retire":
            models.pop("inquiry_separates")
    elif change == "remove":
        pins.clear()
    elif change == "orphan":
        models["nonexistent"] = models["inquiry_span"]
    elif change != "add":
        models["inquiry_span"][change] = "0" * 64
    files[manifest] = json.dumps(pins)
    monkeypatch.setattr(cli, "_committed_compass_pins", lambda _: previous)
    monkeypatch.setattr(cli, "staged_paths", lambda _: changed)
    monkeypatch.setattr(cli, "_index_snapshot", lambda _: (files, files.__getitem__))
    code, report = cli.run_check([], changed=True, skip_corpus=True, require_equations=True)
    remaining = {p.name.removesuffix(cli.MECHANISM_SUFFIX) for p in files
                 if p.name.endswith(cli.MECHANISM_SUFFIX)}
    assert {r["mechanism_id"] for r in report["staged_mechanisms"]} == remaining
    if expected is None:
        assert code == 0 and report["record_equations"]["verified"] == len(remaining)
        assert report["evidence_custody"]["verified_seals"] == len(remaining)
    else:
        assert code == 1 and any(expected in msg for msg in report["failures"])


def test_last_compass_record_cannot_disappear_without_retiring_the_group(monkeypatch):
    root = cli.repo_root()
    manifest = root / cli.COMPASS_MANIFEST
    source = "studies/inquiry/active_inquiry/Inquiry.lean"
    proof = root / cli.COMPASS_ROOT / source
    previous = {source: json.loads(manifest.read_bytes())[source]}
    files = {manifest: json.dumps(previous), proof: proof.read_text()}
    removed = [proof.with_name(name).relative_to(root).as_posix()
               for mid, pin in previous[source]["models"].items()
               for name in (mid + ".mechanism.json", pin["evidence"])]
    monkeypatch.setattr(cli, "_committed_compass_pins", lambda _: previous)
    monkeypatch.setattr(cli, "staged_paths", lambda _: removed)
    monkeypatch.setattr(cli, "_index_snapshot", lambda _: (files, files.__getitem__))
    code, report = cli.run_check([], changed=True, skip_corpus=True)
    assert code == 1 and report["staged_mechanisms"] == []
    for mid in previous[source]["models"]:
        assert any(f"mismatched staged Compass record: {mid}" in msg for msg in report["failures"])

    files[manifest] = "{}"
    removed.append(cli.COMPASS_MANIFEST)
    assert cli.run_check([], changed=True, skip_corpus=True)[0] == 0


@LIVE
def test_full_check_missing_compass_pair_requires_retiring_its_pin(monkeypatch):
    source = "studies/inquiry/active_inquiry/Inquiry.lean"
    study = (cli.repo_root() / cli.COMPASS_ROOT / source).parent
    group = deepcopy(cli._PINS[source])
    missing = study / "evidence_separates.json"
    visible = study / "inquiry_span.mechanism.json"
    original_open, is_file = Path.open, Path.is_file

    def open_visible(path, *args, **kwargs):
        if path == missing:
            raise FileNotFoundError(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(cli, "_PINS", {source: group})
    monkeypatch.setattr(cli, "discover_mechanism_files", lambda _: [visible])
    monkeypatch.setattr(Path, "open", open_visible)
    monkeypatch.setattr(Path, "is_file", lambda p: p != missing and is_file(p))
    code, report = cli.run_check([], changed=False, skip_corpus=True, require_equations=True)
    assert code == 1 and report["record_equations"]["verified"] == 1
    assert "Missing or mismatched Compass record: inquiry_separates" in report["failures"]
    assert any("Missing Compass artifact" in msg and missing.name in msg for msg in report["failures"])
    group["models"].pop("inquiry_separates")
    code, report = cli.run_check([], changed=False, skip_corpus=True, require_equations=True)
    assert code == 0 and report["evidence_custody"]["verified_seals"] == 1


def test_archive_cannot_supply_a_missing_parent(staged_pair):
    files, check = staged_pair
    archive = Q25.parent / "_archive"
    files[archive / Q25.name] = files[Q25]
    files[archive / PARENT.name] = files.pop(PARENT)
    code, report = check(CHILD)
    assert code == 1 and report["evidence_custody"]["external_upstream"] == [str(CHILD)]
    assert not report["staged_evidence"][0]["passed"]


def test_removed_record_cannot_leave_an_orphaned_seal(staged_pair):
    files, check = staged_pair
    files.pop(Q07)
    code, report = check(Q07)
    assert code == 1 and any(CHILD.name in error for error in report["failures"])
    files.pop(CHILD)
    assert check(Q07, CHILD)[0] == 0


@LIVE
def test_nested_seals_resolve_upstream_and_recheck_after_record_removal(staged_pair):
    files, check = staged_pair
    nested = PARENT.parent / "run_1" / PARENT.name
    files[nested] = files.pop(PARENT)
    code, report = check(PARENT, nested)
    assert code == 0, report["failures"]
    assert report["evidence_custody"]["verified_seals"] == 2
    assert report["evidence_custody"]["resolved_upstream"] == 1
    files.pop(Q25)
    code, report = check(Q25)
    assert code == 1
    assert any(PARENT.name in err for err in report["failures"])
    assert report["evidence_custody"]["external_upstream"] == [str(CHILD)]


@LIVE
def test_nested_evidence_belongs_to_the_nearest_indexed_study(staged_pair):
    files, check = staged_pair
    inner = Q25.parent / "child_study"
    files[inner / Q07.name] = files.pop(Q07)
    extra = inner / "runs/run_1/evidence_extra.json"
    files[extra] = files[PARENT]
    # The child's seal cannot borrow a mechanism from its parent directory.
    code, report = check(extra)
    assert code == 1 and any(Q25.name in err for err in report["failures"])
    # A change to the parent only rechecks evidence owned by the parent.
    code, report = check(Q25)
    assert code == 0, report["failures"]
    assert [Path(row["path"]).name for row in report["staged_evidence"]] == [PARENT.name]


@LIVE
def test_full_check_counts_nested_seals_and_resolves_their_links(tmp_path, monkeypatch):
    records = []
    for mechanism, evidence in ((Q25, PARENT), (Q07, CHILD)):
        study = tmp_path / mechanism.stem
        run = study / "results/run_1"
        run.mkdir(parents=True)
        record = study / mechanism.name
        record.write_bytes(mechanism.read_bytes())
        records.append(record)
        (run / evidence.name).write_bytes(evidence.read_bytes())
    archive = run / "_archive"
    archive.mkdir()
    (archive / "evidence_ignored.json").write_text("{}")
    monkeypatch.setattr(cli, "_PINS", {})
    monkeypatch.setattr(cli, "discover_mechanism_files", lambda _: records)
    code, report = cli.run_check([], changed=False, skip_corpus=True, require_equations=True)
    assert code == 0, report["failures"]
    assert report["evidence_custody"]["files_scanned"] == 2
    assert report["evidence_custody"]["verified_seals"] == 2
    assert report["evidence_custody"]["resolved_upstream"] == 1


@LIVE
def test_valid_staged_seal_with_unknown_parent_is_rejected(staged_pair):
    files, check = staged_pair
    files[CHILD] = json.dumps(certify_mechanism_with_evidence(
        Q07, {"run": 3}, upstream_receipt_hash="7" * 64))
    code, report = check(CHILD)
    assert code == 1 and report["evidence_custody"]["verified_seals"] == 2
    assert report["evidence_custody"]["resolved_upstream"] == 0
    assert "FG-REC-005" in report["failures"][0]
