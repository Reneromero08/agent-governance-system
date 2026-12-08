#!/usr/bin/env python3
"""
Provenance Ledger

Immutable ledger for tracking execution provenance:
- Swarm tasks and results
- Who ran what (agent/human provenance)
- Cryptographic verification (Merkle roots)

Note: This is NOT Kahneman's "System 2" (slow thinking).
      System 2 thinking is implemented via hierarchical chunk navigation.
      This is purely an audit/provenance layer.
"""

import sqlite3
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import List, Dict, Optional, Any


def _find_repo_root(start: Path) -> Path:
    for p in start.resolve().parents:
        if (p / ".git").exists():
            return p
    raise RuntimeError("Repository root (.git) not found")


REPO_ROOT = _find_repo_root(Path(__file__))
SWARM_ROOT_REL = "THOUGHT/LAB/AGENTS/turbo_swarm"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_lab_receipt():
    """Load THOUGHT/LAB/_lib/receipt.py by path (no `_lib` namespace reliance)."""
    mod_name = "lab_canonical_receipt"
    if mod_name in sys.modules:
        return sys.modules[mod_name]

    receipt_path = REPO_ROOT / "THOUGHT" / "LAB" / "_lib" / "receipt.py"
    spec = importlib.util.spec_from_file_location(mod_name, str(receipt_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load lab receipt module from {receipt_path}")

    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod

# Add GuardedWriter for write firewall enforcement
try:
    from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter
    from CAPABILITY.PRIMITIVES.write_firewall import FirewallViolation
except ImportError:
    GuardedWriter = None
    FirewallViolation = None

# Configuration
DB_PATH = Path(__file__).resolve().parent / "provenance.db"

class ProvenanceLedger:
    """Immutable ledger for governance and provenance."""
    
    def __init__(self, db_path: Path = DB_PATH, writer: Optional["GuardedWriter"] = None):
        self.db_path = Path(db_path)
        self.writer = writer
        if self.writer is None and GuardedWriter is not None and self.db_path == DB_PATH:
             # Lazy init default writer if we are running in an env that supports it
            self.writer = GuardedWriter(
                project_root=REPO_ROOT,
                durable_roots=[
                    "LAW/CONTRACTS/_runs",
                    SWARM_ROOT_REL
                ]
            )
            self.writer.open_commit_gate()

        if self.writer is not None and self.db_path == DB_PATH:
            self.writer.mkdir_durable(SWARM_ROOT_REL)
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        
    def _init_schema(self):
        """Initialize ledger schema."""
        self.conn.executescript("""
            -- Runs table: High-level execution sessions
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                agent_id TEXT NOT NULL,
                prompt_hash TEXT NOT NULL,
                merkle_root TEXT
            );
            
            -- Tasks table: Individual steps within a run
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                description TEXT NOT NULL,
                status TEXT NOT NULL,
                result_hash TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (run_id) REFERENCES runs(run_id)
            );
            
            -- Provenance table: Who authorized what
            CREATE TABLE IF NOT EXISTS provenance (
                entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
                entity_id TEXT NOT NULL, -- User or Agent ID
                action TEXT NOT NULL,
                target_id TEXT NOT NULL, -- Run ID or Task ID
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                signature TEXT -- Optional digital signature
            );
        """)
        self.conn.commit()
        
    def log_run(self, run_id: str, agent_id: str, prompt: str) -> str:
        """Log a new execution run."""
        prompt_hash = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
        
        with self.conn:
            self.conn.execute(
                "INSERT INTO runs (run_id, agent_id, prompt_hash) VALUES (?, ?, ?)",
                (run_id, agent_id, prompt_hash)
            )
        return run_id
        
    def log_task(self, task_id: str, run_id: str, description: str, status: str = "PENDING"):
        """Log a task within a run."""
        with self.conn:
            self.conn.execute(
                "INSERT INTO tasks (task_id, run_id, description, status) VALUES (?, ?, ?, ?)",
                (task_id, run_id, description, status)
            )
            
    def update_task_result(self, task_id: str, result: str):
        """Update task with result and calculate hash."""
        result_hash = hashlib.sha256(result.encode('utf-8')).hexdigest()
        
        with self.conn:
            self.conn.execute(
                "UPDATE tasks SET status = 'COMPLETED', result_hash = ? WHERE task_id = ?",
                (result_hash, task_id)
            )
            
    def compute_merkle_root(self, run_id: str) -> str:
        """Compute Merkle root for a completed run."""
        cursor = self.conn.execute(
            "SELECT result_hash FROM tasks WHERE run_id = ? ORDER BY task_id",
            (run_id,)
        )
        hashes = [row['result_hash'] for row in cursor if row['result_hash']]
        
        if not hashes:
            return ""
            
        # Simple Merkle Trace (linear chain for now)
        merkle_root = hashes[0]
        for h in hashes[1:]:
            merkle_root = hashlib.sha256((merkle_root + h).encode('utf-8')).hexdigest()
            
        with self.conn:
            self.conn.execute(
                "UPDATE runs SET merkle_root = ? WHERE run_id = ?",
                (merkle_root, run_id)
            )
            
        return merkle_root

    def emit_canonical_receipt(
        self,
        run_id: str,
        parent_receipt_hash: Optional[str] = None,
        pure_catalytic: bool = False,
    ) -> Dict[str, Any]:
        """
        Emit a canonical `thought.catalytic_receipt.v1` receipt for a swarm run.

        pre_sha256 is the run's prompt hash; post_sha256 is the run's Merkle
        root (falling back to the prompt hash when no task has completed).
        """
        row = self.conn.execute(
            "SELECT agent_id, prompt_hash, merkle_root FROM runs WHERE run_id = ?",
            (run_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown run_id: {run_id!r}")

        agent_id = row["agent_id"]
        prompt_hash = row["prompt_hash"]
        merkle_root = row["merkle_root"]

        count_row = self.conn.execute(
            "SELECT COUNT(*) FROM tasks WHERE run_id = ?",
            (run_id,)
        ).fetchone()
        task_count = int(count_row[0]) if count_row is not None else 0

        if not merkle_root:
            merkle_root = self.compute_merkle_root(run_id)
        post_sha256 = merkle_root or prompt_hash

        receipt_mod = _load_lab_receipt()
        return receipt_mod.build_receipt(
            layer="conversation_bundle",
            operation="swarm_run",
            pre_sha256=prompt_hash,
            post_sha256=post_sha256,
            parent_receipt_hash=parent_receipt_hash,
            pure_catalytic=pure_catalytic,
            metadata={
                "producer": "turbo_swarm",
                "run_id": run_id,
                "agent_id": agent_id,
                "task_count": task_count,
            },
        )

    def close(self):
        """Close database connection."""
        self.conn.close()

def main():
    """Demo: Provenance ledger usage."""
    repo_root = REPO_ROOT
    writer = GuardedWriter(
        project_root=repo_root,
        durable_roots=[
            "LAW/CONTRACTS/_runs",
            SWARM_ROOT_REL
        ]
    )
    writer.open_commit_gate()
    ledger = ProvenanceLedger(writer=writer)
    
    run_id = f"run_{int(time.time())}"
    print(f"Logging Run: {run_id}")
    ledger.log_run(run_id, "agent-007", "Build the Death Star")
    
    task_id = f"task_{int(time.time())}"
    ledger.log_task(task_id, run_id, "Procure Kyber Crystals")
    
    # Simulate work
    ledger.update_task_result(task_id, "Success: Crystals obtained from Ilum.")
    
    # Verify
    root = ledger.compute_merkle_root(run_id)
    print(f"Run Merkle Root: {root}")
    
    ledger.close()

if __name__ == "__main__":
    main()
