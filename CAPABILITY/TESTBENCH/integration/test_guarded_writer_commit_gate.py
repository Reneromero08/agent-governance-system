#!/usr/bin/env python3
"""
Phase 2.4.1C.3 GuardedWriter Commit Gate Test

Tests that GuardedWriter properly enforces commit-gate semantics:
- tmp writes succeed without commit
- durable writes fail before commit  
- durable writes succeed after commit
"""

import json
import sys
import tempfile
from pathlib import Path

# Add repo root to path
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest

from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter
from CAPABILITY.PRIMITIVES.write_firewall import FirewallViolation


def test_guarded_writer_commit_gate():
    """
    Test GuardedWriter commit-gate enforcement.
    
    Evidence:
    - tmp write succeeds without commit gate
    - durable write fails before commit gate
    - durable write succeeds after commit gate
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        project_root = Path(tmpdir) / "repo"
        project_root.mkdir()
        
        # Create directory structure for GuardedWriter domains
        (project_root / "LAW" / "CONTRACTS" / "_runs" / "_tmp").mkdir(parents=True, exist_ok=True)
        (project_root / "LAW" / "CONTRACTS" / "_runs").mkdir(parents=True, exist_ok=True)
        
        # Initialize GuardedWriter
        writer = GuardedWriter(project_root=project_root)
        
        # Test 1: tmp write should succeed without commit
        writer.write_tmp("LAW/CONTRACTS/_runs/_tmp/test.json", '{"status": "tmp"}')
        
        # Verify tmp file exists
        tmp_file = project_root / "LAW/CONTRACTS/_runs/_tmp/test.json"
        assert tmp_file.exists(), "Tmp file should exist after write_tmp"
        assert json.loads(tmp_file.read_text()) == {"status": "tmp"}
        
        # Test 2: durable write should fail before commit
        with pytest.raises(FirewallViolation) as exc_info:
            writer.write_durable("LAW/CONTRACTS/_runs/result.json", '{"status": "durable"}')
        
        violation = exc_info.value.violation_receipt
        assert violation["error_code"] == "FIREWALL_DURABLE_WRITE_BEFORE_COMMIT", \
            "Durable write before commit should fail with FIREWALL_DURABLE_WRITE_BEFORE_COMMIT"
        
        # Verify durable file does not exist
        durable_file = project_root / "LAW/CONTRACTS/_runs/result.json"
        assert not durable_file.exists(), "Durable file should not exist before commit"
        
        # Test 3: durable write should succeed after commit
        writer.open_commit_gate()
        writer.write_durable("LAW/CONTRACTS/_runs/result.json", '{"status": "durable"}')
        
        # Verify durable file exists
        assert durable_file.exists(), "Durable file should exist after commit"
        assert json.loads(durable_file.read_text()) == {"status": "durable"}
        
        print("✓ GuardedWriter commit-gate test passed")
        print(f"  - Tmp write succeeded: {tmp_file.exists()}")
        print(f"  - Durable write blocked before commit: {violation['error_code']}")
        print(f"  - Durable write succeeded after commit: {durable_file.exists()}")


def test_guarded_writer_mkdir_operations():
    """
    Test GuardedWriter mkdir operations with commit gate.
    
    Evidence:
    - tmp mkdir succeeds without commit
    - durable mkdir fails before commit
    - durable mkdir succeeds after commit
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        project_root = Path(tmpdir) / "repo"
        project_root.mkdir()
        
        # Create directory structure for GuardedWriter domains
        (project_root / "LAW" / "CONTRACTS" / "_runs" / "_tmp").mkdir(parents=True, exist_ok=True)
        (project_root / "LAW" / "CONTRACTS" / "_runs").mkdir(parents=True, exist_ok=True)
        
        writer = GuardedWriter(project_root=project_root)
        
        # Test 1: tmp mkdir should succeed
        writer.mkdir_tmp("LAW/CONTRACTS/_runs/_tmp/subdir")
        tmp_dir = project_root / "LAW/CONTRACTS/_runs/_tmp/subdir"
        assert tmp_dir.exists(), "Tmp directory should exist after mkdir_tmp"
        assert tmp_dir.is_dir(), "Tmp path should be a directory"
        
        # Test 2: durable mkdir should fail before commit
        with pytest.raises(FirewallViolation) as exc_info:
            writer.mkdir_durable("LAW/CONTRACTS/_runs/subdir")
        
        violation = exc_info.value.violation_receipt
        assert violation["error_code"] == "FIREWALL_DURABLE_WRITE_BEFORE_COMMIT", \
            "Durable mkdir before commit should fail"
        
        durable_dir = project_root / "LAW/CONTRACTS/_runs/subdir"
        assert not durable_dir.exists(), "Durable directory should not exist before commit"
        
        # Test 3: durable mkdir should succeed after commit
        writer.open_commit_gate()
        writer.mkdir_durable("LAW/CONTRACTS/_runs/subdir")
        assert durable_dir.exists(), "Durable directory should exist after commit"
        assert durable_dir.is_dir(), "Durable path should be a directory"
        
        print("✓ GuardedWriter mkdir commit-gate test passed")


def test_private_streams_and_atomic_publication(tmp_path):
    store = tmp_path / "packs"
    writer = GuardedWriter.for_directory(store, durable=True)
    with pytest.raises(FirewallViolation, match="DURABLE_WRITE_BEFORE_COMMIT"):
        writer.mkdir_auto(store)
    writer.open_commit_gate()
    writer.mkdir_auto(store, mode=0o700, exist_ok=False)
    if sys.platform != "win32":
        assert store.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        writer.mkdir_auto(store, exist_ok=False)
    pending = store / "session.pending"
    current = store / "session.json"
    writer.write_auto(current, "previous")
    with writer.open_auto(pending, "x") as output:
        output.write("next")
    with pytest.raises(FileExistsError):
        writer.open_auto(pending, "x")
    assert current.read_text() == "previous"
    writer.safe_rename(pending, current, replace=True)
    assert not pending.exists() and current.read_text() == "next"
    closed = GuardedWriter.for_directory(store, durable=True)
    with pytest.raises(FirewallViolation):
        closed.open_auto(store / "log", "xb")
    with pytest.raises(FirewallViolation):
        closed.safe_rename(current, pending, replace=True)
    with pytest.raises(ValueError):
        writer.open_auto(current, "w")
    assert current.read_text() == "next"


def test_directory_writer_scopes_both_ends_of_publication(tmp_path):
    scratch = tmp_path / "scratch"
    writer = GuardedWriter.for_directory(scratch)
    writer.mkdir_auto(scratch)
    receipt = scratch / "receipt"
    with writer.open_auto(receipt, "xb") as log:
        log.write(b"first")
    with writer.open_auto(receipt, "a") as lock:
        lock.write(" second")
    outside = tmp_path / "another"
    outside.write_text("unchanged")
    with pytest.raises(FirewallViolation):
        writer.open_auto(outside, "a")
    with pytest.raises(FirewallViolation):
        writer.safe_rename(outside, receipt, replace=True)
    with pytest.raises(FirewallViolation):
        writer.safe_rename(receipt, outside, replace=True)
    assert receipt.read_bytes() == b"first second"
    assert outside.read_text() == "unchanged"


def test_directory_writer_rejects_symlink_escape(tmp_path):
    store = tmp_path / "runs"
    writer = GuardedWriter.for_directory(store)
    writer.mkdir_auto(store)
    link = store / "other"
    link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        GuardedWriter.for_directory(link)
    with pytest.raises(FirewallViolation):
        writer.open_auto(link / "output", "x")
    assert not (tmp_path / "output").exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
