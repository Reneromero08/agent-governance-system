import ast
from pathlib import Path

import pytest

from _refactor import graph_audit
from _tools import adapter_links as registry, lab, lab_drift, lab_inventory, scaffold


def test_scaffold_consults_one_pinned_driver_before_creation(monkeypatch, capsys):
    monkeypatch.setattr(Path, "mkdir", lambda *_: pytest.fail("unexpected creation"))
    driver = registry.COMPASS + "studies/inquiry/active_inquiry/verify.py"
    assert lab.main(["scaffold", "proof", "CAT_CAS/example_study", "--like", driver]) == 0
    preview = capsys.readouterr().out
    assert f"Consider {registry.FORMAL} · kernel" in preview
    assert f"Consider {registry.FORMAL} · verify_pair" in preview
    assert (registry.FORMAL, "verify_pair") in registry.for_driver(registry.COMPASS + "studies/geometry/blind_geometry/verify.py")
    for bad in ("../x.py", "CAT_CAS/no_such_driver.py", "_tools/README.md"):
        with pytest.raises(ValueError):
            scaffold.scaffold("proof", "CAT_CAS/example_study", create=True, like=bad)


def test_no_scan_for_default_templates(monkeypatch):
    monkeypatch.setattr(registry, "signatures", lambda *_: pytest.fail("unexpected scan"))
    for kind in scaffold.RECIPES:
        tips = dict(scaffold.recommendations(kind, Path("CAT_CAS/study")))
        assert {registry.CAT_INPUT, registry.HASH} <= tips.keys()
        assert (registry.FORMAL in tips) == (kind == "proof")
    assert registry.GUEST in dict(scaffold.recommendations("measurement", Path(registry.BRIDGE + "new")))


def test_new_helper_and_other_findings_survive_together():
    path = "lane/driver.py"
    files = {path: "a", registry.HASH: "b"}
    tree = ast.parse("def renamed(x): return digest(x)\nimport sys\nsys.path.append('x')")
    fn, = lab_inventory.functions(path, tree, files, numeric=False)
    routes = {fn["signature"]: (registry.HASH, "sha256_file", "old.py")}
    changed = [(path, tree)]
    rows = list(lab_drift.compare({path}, [], changed, files, routes=routes))
    assert {r["kind"] for r in rows} == {"sys.path edit", "review for new callers"}
    assert not list(lab_drift.compare({path}, changed, changed, files, routes=routes))
    changed = [(path, ast.parse("def renamed(x): return digest(x+1)"))]
    assert not list(lab_drift.compare({path}, [], changed, files, routes=routes))


@pytest.mark.parametrize("kind", list(graph_audit.REVIEW_KINDS))
def test_review_edges_are_opt_in_and_do_not_forge_input_pins(monkeypatch, kind):
    report = dict(audit=graph_audit.REVIEW_KINDS[kind], skipped=[], inventory=[
        dict(path="a", target="", kind="unmatched"),
        dict(path="a", target="b", kind="candidate", line=3, named=True)])
    if kind == "consumer":
        report["inventory"][1]["name"] = "external consumer"
    if kind == "decision":
        for row in report["inventory"]:
            row.update(name="lane/001", status="STOP_LOCAL_TUNING", current=True,
                       prior=None, evidence=None, comparisons={"case": {}})
    if kind == "blind":
        report["inventory"][1]["result"] = dict(releases=dict(unit="case", count=3, calibrated=2))
    monkeypatch.setattr(lab_inventory, "audit", lambda db, mode: report)
    edge, = graph_audit.review_edges(None, kind)
    assert edge[:3] == ("THOUGHT/LAB/a", "THOUGHT/LAB/b", kind)
    assert edge[3] != "sha256"
    if kind == "consumer":
        assert edge[3:] == ("external", 0, "external consumer")
    if kind == "theorem_receipt":
        assert edge[4] == 3
    if kind == "blind":
        assert "holdout unit=case, releases=3, calibrated=2" in edge[-1]
    if kind == "decision":
        assert "STOP_LOCAL_TUNING" in edge[-1] and "paired holdouts=1" in edge[-1]
    report["skipped"].append("a")
    with pytest.raises(ValueError, match="Incomplete"):
        list(graph_audit.review_edges(None, kind))
