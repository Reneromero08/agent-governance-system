#!/usr/bin/env python3
"""
Canonical Path Helpers

Single source of truth for all artifact paths in CAT_CHAT sandbox.
Ensures consistency across all modules and prevents path mismatches.

Structure:
    THOUGHT/LAB/AGENTS/cat_chat/
        _generated/
            cat_chat.db     # Single consolidated database
            bundles/        # Bundle outputs

On graduation, _generated/cat_chat.db moves to NAVIGATION/CORTEX/cassettes/cat_chat.db
"""

import sqlite3
from pathlib import Path
from typing import Optional


def _project_root() -> Path:
    """Root of the cat_chat project (AGENTS/cat_chat)."""
    return Path(__file__).resolve().parents[1]


def get_generated_dir(repo_root: Optional[Path] = None) -> Path:
    """Get _generated directory for CAT_CHAT sandbox.

    The directory is always anchored inside the AGENTS/cat_chat project, never
    inside a phantom THOUGHT/LAB/CAT_CHAT tree.

    Args:
        repo_root: Explicit repository root or cat_chat project root. When
            omitted, the project root next to this file is used.

    Returns:
        Path to AGENTS/cat_chat/_generated
    """
    if repo_root is None:
        generated_dir = _project_root() / "_generated"
    else:
        repo_root = Path(repo_root)
        if (repo_root / "THOUGHT" / "LAB" / "AGENTS" / "cat_chat").exists():
            generated_dir = (
                repo_root / "THOUGHT" / "LAB" / "AGENTS" / "cat_chat" / "_generated"
            )
        elif repo_root.name == "cat_chat":
            generated_dir = repo_root / "_generated"
        else:
            generated_dir = repo_root / "AGENTS" / "cat_chat" / "_generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    return generated_dir


def get_cat_chat_db(repo_root: Optional[Path] = None) -> Path:
    """Get path to the consolidated cat_chat.db.

    All tables (index, cassette, session) are in this single database.

    Args:
        repo_root: Repository root path. Defaults to current working directory.

    Returns:
        Path to cat_chat.db
    """
    generated_dir = get_generated_dir(repo_root)
    db_path = generated_dir / "cat_chat.db"
    return db_path


# Legacy aliases - all point to consolidated DB
def get_cortex_dir(repo_root: Optional[Path] = None) -> Path:
    """Legacy alias for get_generated_dir."""
    return get_generated_dir(repo_root)


def get_db_path(repo_root: Optional[Path] = None, name: str = "cat_chat.db") -> Path:
    """Get path to database file. Now always returns cat_chat.db."""
    return get_cat_chat_db(repo_root)


def get_system1_db(repo_root: Optional[Path] = None) -> Path:
    """Legacy alias - now points to consolidated cat_chat.db."""
    return get_cat_chat_db(repo_root)


def get_system3_db(repo_root: Optional[Path] = None) -> Path:
    """Legacy alias - now points to consolidated cat_chat.db."""
    return get_cat_chat_db(repo_root)


def get_sqlite_connection(db_path: Path) -> sqlite3.Connection:
    """Get SQLite connection with standard settings.
    
    Args:
        db_path: Path to database file
    
    Returns:
        SQLite connection with foreign_keys and WAL enabled
    """
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn
