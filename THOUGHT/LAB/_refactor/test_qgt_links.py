import json

from _refactor.qgt_links import REVIEW, ROOT, classify


def test_reviewed_upstream_snapshot():
    rows = list(classify())
    assert len(set(rows)) == len(rows) == 43
    assert len({(ROOT / name).parent.joinpath(old).resolve() for name, _, old, _ in rows}) == 25
    assert {status for *_, status in rows} == {"upstream-missing"}


def test_restored_and_edited_documents(tmp_path):
    data = json.loads(REVIEW.read_text())
    name = "docs/FAQ.md"
    record = data["sources"][name]
    review = tmp_path / "test.json"
    review.write_text(json.dumps({"sources": {name: record}}))
    doc = tmp_path / name
    doc.parent.mkdir()
    doc.write_bytes((ROOT / name).read_bytes())
    (doc.parent / "API.md").touch()
    assert next(classify(tmp_path, review))[-1] == "present"
    doc.write_text("changed")
    assert next(classify(tmp_path, review))[-1] == "review"
