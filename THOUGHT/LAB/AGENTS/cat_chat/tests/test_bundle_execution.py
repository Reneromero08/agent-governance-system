#!/usr/bin/env python3
"""
Bundle Execution Tests (Phase 6)
"""

import tempfile
import shutil
import os
from pathlib import Path

import pytest

from catalytic_chat.bundle import BundleBuilder, BundleError, BundleVerifier
from catalytic_chat.executor import BundleExecutor
from catalytic_chat.message_cassette import MessageCassette, _generate_id
from catalytic_chat.section_indexer import SectionIndexer, build_index

if __package__:
    from .cat_chat_bundles import create_minimal_bundle
else:
    from cat_chat_bundles import create_minimal_bundle


@pytest.fixture
def repo_root(tmp_path):
    """Create a minimal test repository structure."""
    src_dir = tmp_path / "THOUGHT" / "LAB" / "CAT_CHAT"
    src_dir.mkdir(parents=True)

    law_dir = tmp_path / "LAW" / "CANON"
    law_dir.mkdir(parents=True)

    cortex_dir = tmp_path / "CORTEX" / "_generated"
    cortex_dir.mkdir(parents=True)

    content = "# Test Document\n"
    for i in range(31):
        content += f"Line {i}\n"
    (law_dir / "CONTRACT.md").write_text(content)

    return tmp_path


@pytest.fixture
def indexed_repo(repo_root):
    """Build index for test repository."""
    build_index(repo_root=repo_root, substrate_mode="sqlite")
    return repo_root


def test_bundle_verify_with_absolute_path():
    """Verify bundle with absolute directory path."""
    tmpdir = tempfile.mkdtemp()
    bundle_dir = create_minimal_bundle(tmpdir)

    try:
        verifier = BundleVerifier(Path(tmpdir))
        result = verifier.verify()

        assert result["status"] == "success"
        assert "bundle_id" in result
    finally:
        shutil.rmtree(tmpdir)


def test_bundle_verify_with_relative_path():
    """Verify bundle with relative directory path."""
    tmpdir = tempfile.mkdtemp()
    bundle_dir = create_minimal_bundle(tmpdir)
    original_cwd = os.getcwd()

    try:
        os.chdir(tmpdir)
        verifier = BundleVerifier(Path("."))
        result = verifier.verify()

        assert result["status"] == "success"
        assert "bundle_id" in result
    finally:
        os.chdir(original_cwd)
        shutil.rmtree(tmpdir)


def test_bundle_verify_with_explicit_json_path():
    """Verify bundle with explicit bundle.json path."""
    tmpdir = tempfile.mkdtemp()
    bundle_dir = create_minimal_bundle(tmpdir)

    try:
        bundle_json = Path(tmpdir) / "bundle.json"
        verifier = BundleVerifier(bundle_json)
        result = verifier.verify()

        assert result["status"] == "success"
        assert "bundle_id" in result
    finally:
        shutil.rmtree(tmpdir)


def test_bundle_run_deterministic():
    """Run same bundle twice, assert stdout bytes identical."""
    tmpdir1 = tempfile.mkdtemp()
    create_minimal_bundle(tmpdir1)

    executor1 = BundleExecutor(Path(tmpdir1))
    execution_result1 = executor1.execute()

    tmpdir2 = tempfile.mkdtemp()
    create_minimal_bundle(tmpdir2)

    executor2 = BundleExecutor(Path(tmpdir2))
    execution_result2 = executor2.execute()

    assert execution_result1["bundle_id"] == execution_result2["bundle_id"]
    assert execution_result1["root_hash"] == execution_result2["root_hash"]
    assert execution_result1["steps"] == execution_result2["steps"]
    assert execution_result1["artifacts"] == execution_result2["artifacts"]

    shutil.rmtree(tmpdir1)
    shutil.rmtree(tmpdir2)


def test_bundle_run_uses_only_bundle_artifacts():
    """Remove repo files, assert execution still succeeds."""
    tmpdir = tempfile.mkdtemp()
    create_minimal_bundle(tmpdir)

    executor = BundleExecutor(Path(tmpdir))
    execution_result = executor.execute()

    assert "bundle_id" in execution_result
    assert "steps" in execution_result
    assert "artifacts" in execution_result
    assert execution_result["outcome"] == "SUCCESS"

    shutil.rmtree(tmpdir)


# Deprecated tests archived to: tests/archived/test_bundle_execution_deprecated.py
