"""Contracts for the read-only Markdown consumers, independent of local metadata."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

from NAVIGATION.CORTEX.semantic import indexer
from NAVIGATION.CORTEX.semantic.scl import SemioticLayer
from NAVIGATION.PROOFS.COMPRESSION import corpus_spec


def skill(monkeypatch, path):
    # Some standalone skills bootstrap sibling imports.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    script = indexer.REPO_ROOT / "CAPABILITY/SKILLS" / path
    spec = importlib.util.spec_from_file_location("tested_skill", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def documents(tmp_path, monkeypatch):
    names = []

    def git(args):
        if "rev-parse" in args:
            return str(tmp_path).encode() + b"\n"
        assert "ls-files" in args and "-z" in args and ":(top,exclude)AGENTS.md" in args
        return "\0".join(names).encode() + b"\0"

    monkeypatch.setattr(indexer.subprocess, "check_output", git)
    monkeypatch.setattr(corpus_spec, "REPO_ROOT", tmp_path)

    def add(name, data=b"## Example\nTest\n"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        names.append(name)
        return path

    return add, names


def test_tracked_files_exclude_private_generated_missing_and_links(tmp_path, documents):
    add, names = documents
    for name in ("z.md", "a.md", "meta/index.md", "archive/old.md", "_generated/run.md",
                 "AGENTS.md", "_runs/output.md", "doc.txt", ".cache/report.md"):
        add(name)
    (tmp_path / "link.md").symlink_to(tmp_path / "a.md")
    (tmp_path / "links").symlink_to(tmp_path, target_is_directory=True)
    names.extend(["gone.md", "link.md", "links/a.md", "a.md", "../a.md", "/a.md"])
    assert indexer.tracked_markdown(tmp_path) == ["a.md", "z.md"]
    for name in ("link.md", "links/a.md", "AGENTS.md", "../a.md"):
        with pytest.raises(FileNotFoundError):
            indexer.read_document(tmp_path, name)


def test_fingerprints_cover_bytes_membership_and_section_content(tmp_path, documents):
    add, _ = documents
    raw = b"# Heading\r\nv1\xb7v2\r\n"
    path = add("old.md", raw)
    add("blank.md", b"")
    digest, text = indexer.read_document(tmp_path, "old.md")
    assert digest == hashlib.sha256(raw).hexdigest()
    assert "v1\u00b7v2" in text
    paths = indexer.tracked_markdown(tmp_path)
    first = indexer.fingerprint(tmp_path, paths)
    assert first == indexer.fingerprint(tmp_path, paths[::-1])
    assert (first["files"], first["sections"]) == (2, 1)
    path.write_bytes(text.encode())
    second = indexer.fingerprint(tmp_path, paths)
    assert first["file_sha256"] != second["file_sha256"]
    assert first["section_sha256"] == second["section_sha256"]
    path.write_text("# Heading\nchanged\n", encoding="utf-8")
    assert second["section_sha256"] != indexer.fingerprint(tmp_path, paths)["section_sha256"]


def test_proof_verifies_selected_current_content_and_rejects_legacy_ids(documents):
    add, names = documents
    target = add("LAW/rules/one.md")
    extra = add("experiment.md")
    spec = corpus_spec.get_default_spec()
    assert spec.baseline.get_filtered_files() == ["LAW/rules/one.md"]
    assert spec.verify_anchor()
    extra.write_text("unrelated", encoding="utf-8")
    assert spec.verify_anchor()
    spec.anchor.file_index_path = "legacy/files"
    assert not spec.verify_anchor()
    spec.compute_anchor()
    target.write_text("new", encoding="utf-8")
    assert not spec.verify_anchor()
    spec.compute_anchor()
    add("LAW/rules/two.md")
    assert not spec.verify_anchor()
    spec.compute_anchor()
    names.remove("LAW/rules/one.md")
    assert not spec.verify_anchor()
    spec.baseline.include_patterns = ["*.none"]
    assert not spec.verify_anchor()
    with pytest.raises(ValueError, match="empty"):
        spec.compute_anchor()


def test_missing_git_or_empty_sources_fail_closed(tmp_path, documents, monkeypatch):
    with pytest.raises(ValueError, match="No eligible"):
        indexer.tracked_markdown(tmp_path)
    monkeypatch.setattr(indexer.subprocess, "check_output", Mock(side_effect=FileNotFoundError))
    with pytest.raises(FileNotFoundError):
        corpus_spec.get_default_spec()


def test_sections_respect_fences_slug_collisions_and_line_numbers():
    text = "intro\n## A\n~~~txt\n# Fake\n~~~\n## A\nbody\n## A-1\n## \u03b1\n"
    spans = list(indexer.sections(text))
    assert [x[:3] for x in spans] == [
        ("root", 1, 1), ("a", 2, 5), ("a-1", 6, 7), ("a-1-1", 8, 8), ("\u03b1", 9, 9),
    ]
    assert "".join(span[3] for span in spans) == text
    assert [s[0] for s in indexer.sections("# Root\r\n## Text\r\n")] == ["root", "text"]


def test_symbols_load_only_selected_file_and_reject_stale_content(tmp_path, documents, monkeypatch):
    add, _ = documents
    target = add("Note.md", b"# A\nfirst\n# A\nsecond\n## End\nprivate\n")
    add("elsewhere/Other.md")
    read = Mock(wraps=indexer.read_document)
    monkeypatch.setattr(indexer, "read_document", read)
    layer = SemioticLayer(root=tmp_path)
    prompt = layer.expand_prompt("Read @Note#a-1. mail@Note and @Unknown")
    assert "# A\nsecond\n" in prompt and "private" not in prompt and "first" not in prompt
    assert "mail@Note and @Unknown" in prompt
    read.assert_called_once_with(tmp_path, "Note.md")
    assert layer.resolve("@Note#absent") is None
    target.write_text("# A\nchanged", encoding="utf-8")
    assert layer.expand_prompt("@Note#a") == "@Note#a"
    layer.generate_symbols()
    assert layer.resolve("@Note#a") == "# A\nchanged"
    assert not (tmp_path / "meta").exists()


def test_qualified_aliases_preserve_duplicate_filenames(tmp_path, documents):
    add, _ = documents
    for folder in ("", "one/sub/", "two/sub/", "three/sub/"):
        add(folder + "Report.md", folder.encode())
    layer = SemioticLayer(root=tmp_path)
    files = {k: v["target"] for k, v in layer.registry.items() if v["type"] == "file"}
    assert len(files) == len(set(files.values())) == 4
    assert files["@Report"] == "Report.md"
    assert layer.resolve("@sub/Report") is None
    assert layer.resolve("@two/sub/Report") == "two/sub/"
    for symbol, name in files.items():
        assert layer.resolve(symbol) == name[:-len("Report.md")]


def test_inbox_reads_requested_directory_including_new_reports(tmp_path, monkeypatch):
    ledger = skill(monkeypatch, "inbox/inbox-report-writer/generate_inbox_ledger.py")
    inbox = tmp_path / "custom"
    (inbox / "topic").mkdir(parents=True)
    first = inbox / "a.md"
    first.write_text("one", encoding="utf-8")
    (inbox / "alias.md").symlink_to(first)
    assert ledger.list_inbox_markdown_files(inbox) == [first]
    new = inbox / "topic/new.md"
    new.write_text("two", encoding="utf-8")
    assert ledger.list_inbox_markdown_files(inbox) == [first, new]
    assert ledger.scan_inbox_directory(inbox)["total_files"] == 2


def test_prompt_receipt_hashes_live_pack_even_when_lint_fails(tmp_path, monkeypatch):
    runner = skill(monkeypatch, "utilities/prompt-runner/run.py")
    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(runner, "ALLOWED_OUTPUT_ROOT", tmp_path / "out")
    monkeypatch.setattr(runner, "GuardedWriter", Mock())
    prompt = "NAVIGATION/PROMPTS/test.md"
    source = tmp_path / prompt
    source.parent.mkdir(parents=True)
    source.write_bytes(b"# incomplete prompt\n")
    request = {"task_id": "test", "prompt_path": prompt, "output_dir": "out"}
    monkeypatch.setattr(runner, "_load_json", lambda _: request)
    monkeypatch.setattr(sys, "argv", ["run.py", "input.json", "output.json"])
    outputs = {}

    def capture(path, data, writer):
        outputs[path.name] = data

    monkeypatch.setattr(runner, "_atomic_write_bytes", capture)
    original = runner._sha256_file
    monkeypatch.setattr(runner, "_sha256_file", lambda p: (
        hashlib.sha256(outputs[p.name]).hexdigest() if p.name in outputs else original(p)
    ))
    assert runner.main() == 0
    result = json.loads(outputs["output.json"])
    assert result["cortex_index"] == "direct-prompt-pack"
    assert result["prompt_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result["errors"] and result["result"] != "OK"


def test_summary_keeps_existing_format_and_digest(monkeypatch, tmp_path):
    toolkit = skill(monkeypatch, "cortex-toolkit/run.py")
    assert set(toolkit.OPERATIONS) == {"summarize", "verify_cas"}
    writer = Mock()
    record = {"section_id": "x::y", "start_line": 4, "end_line": 6, "hash": "123456789"}
    payload = {"record": record, "slice_text": "## Title\n- item\nbody"}
    assert toolkit.op_summarize(payload, tmp_path / "out.json", writer) == 0
    result = json.loads(writer.write_auto.call_args.args[1])
    expected = "source: x::y:4-6#12345678\n- Title\n- item\n- body"
    assert result["summary_md"] == expected
    assert result["safe_filename"] == "x__y_" + hashlib.sha256(b"x::y").hexdigest()[:8]
    assert result["summary_sha256"] == hashlib.sha256(expected.encode()).hexdigest()
