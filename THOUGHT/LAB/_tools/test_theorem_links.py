"""Check discovery without executing research or invoking a proof engine."""
from hashlib import sha256

import pytest

from _tools import theorem_links as tl
from _tools.lab_drift import LAB, git


def current():
    records = list(tl._receipts((LAB / tl.CATOS).read_bytes()))
    files = {p: sha256((LAB / p).read_bytes()).hexdigest()
             for p in (tl.PROVIDER, tl.LIBRARY, tl.CATALOGUE, tl.CATOS)}
    for _, src, pin, dst, digest, _ in records:
        files.update({src: pin, dst: digest})
    return git("rev-parse", "HEAD").decode().strip(), files


def test_link_all_modules_and_preserve_conditions():
    head, files = current()
    rows = tl.links(head, files)
    assert len({r["path"] for r in rows}) == 14
    assert len(rows) == len({(r["sha256"], r["lean"]) for r in rows}) == 280
    assert sum(r["named"] for r in rows) == 140
    row, = tl.links(head, files, "bulk_quorum")
    assert row["name"] == "wave11.bulk_quorum_survival_bound"
    assert "hdrop" in row["binders"] and row["checker"] == "_tools/qcat_proofs.py"
    assert sum(r["named"] for r in rows if r["checker"] == "_tools/catos_replay.py") == 30
    for path in {row["path"] for row in rows}:
        lines = (LAB / path).read_text().splitlines()
        for item in (row for row in rows if row["path"] == path):
            assert item["lean"].split(".")[-1] in lines[item["line"] - 1]


def test_comments_literals_and_bad_declaration_sets():
    source = ('/- x /- nested -/ --\ntheorem false1\n-/\nnamespace Real\n'
              'def s := "escaped \\" -- /-\ntheorem false2"\n'
              '-- theorem false3\ntheorem x : True := by trivial\nend Real\n')
    rows = [dict(path="a", lean="Real.x")]
    tl._locations(rows, {"a": source.encode()})
    assert rows[0]["line"] == 8
    for extra in ('/-', '"', '-/', 'r#"raw"#', 'theorem extra', source):
        with pytest.raises(ValueError):
            tl._locations(rows, {"a": (source + extra).encode()})


@pytest.mark.parametrize("key", [tl.CATALOGUE, tl.LIBRARY, "source", "result"])
def test_fail_closed_on_drift(key):
    head, files = current()
    _, path, _, result, *_ = next(tl._receipts((LAB / tl.CATOS).read_bytes()))
    files[{"source": path, "result": result}.get(key, key)] = "0" * 64
    with pytest.raises(ValueError):
        tl.links(head, files, "unrelated")


def test_duplicate_module_is_rejected():
    library = {"a": dict(path="x", sha256="d", named=[])}
    catalogue = {"a": dict(source="d", theorems={})}
    with pytest.raises(ValueError, match="pin mismatch"):
        list(tl.join(library, catalogue, [("a", "x", "d", "r", "h", "test")] * 2,
                     {"x": "d", "r": "h"}))
