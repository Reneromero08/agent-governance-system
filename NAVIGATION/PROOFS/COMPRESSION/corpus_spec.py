#!/usr/bin/env python3
"""
Phase 6.4.6-6.4.7: Corpus and Context Specifications

Defines:
- Baseline corpus: explicit file allowlist with integrity anchors (6.4.6)
- Compressed context: retrieval method, parameters, deterministic tie-breaking (6.4.7)

All specifications must be reproducible and deterministic.
"""

from __future__ import annotations

from datetime import datetime, timezone
import subprocess
import sys
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(0, str(REPO_ROOT))
try:
    from NAVIGATION.CORTEX.semantic import indexer
finally:
    sys.path.pop(0)


@dataclass
class CorpusAnchor:
    """
    Integrity anchor for baseline corpus (6.4.6).

    Provides deterministic verification that corpus hasn't changed.
    """
    file_index_path: str
    file_index_sha256: str
    section_index_path: str
    section_index_sha256: str
    git_rev: Optional[str] = None
    timestamp_utc: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_index_path": self.file_index_path,
            "file_index_sha256": self.file_index_sha256,
            "section_index_path": self.section_index_path,
            "section_index_sha256": self.section_index_sha256,
            "git_rev": self.git_rev,
            "timestamp_utc": self.timestamp_utc,
        }

    @classmethod
    def compute(cls, git_rev: Optional[str] = None,
                baseline: Optional[BaselineCorpusSpec] = None) -> CorpusAnchor:
        """Anchor exactly the Markdown selected by the baseline filters."""
        paths = (baseline or BaselineCorpusSpec()).get_filtered_files()
        snapshot = indexer.fingerprint(REPO_ROOT, paths)
        return cls(
            file_index_path=indexer.SOURCE + "/files",
            file_index_sha256=snapshot["file_sha256"],
            section_index_path=indexer.SOURCE + "/sections",
            section_index_sha256=snapshot["section_sha256"],
            git_rev=git_rev,
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

    def verify(self, baseline: Optional[BaselineCorpusSpec] = None) -> bool:
        """Reject legacy anchors, changed content and unavailable inputs."""
        try:
            current = CorpusAnchor.compute(baseline=baseline)
        except (OSError, ValueError, subprocess.CalledProcessError):
            return False
        return (
            self.file_index_path == current.file_index_path
            and self.section_index_path == current.section_index_path
            and self.file_index_sha256 == current.file_index_sha256
            and self.section_index_sha256 == current.section_index_sha256
        )


@dataclass
class BaselineCorpusSpec:
    """
    Baseline corpus specification (6.4.6).

    Defines what files are included and how token counts are aggregated.
    """
    # Aggregation mode
    aggregation_mode: str = "sum_per_file"  # or "tokenize_concatenated"

    # Path filters (explicit allowlist)
    include_patterns: List[str] = field(default_factory=lambda: [
        "LAW/**/*.md",
        "LAW/**/*.json",
        "NAVIGATION/**/*.md",
        "NAVIGATION/**/*.py",
        "CANON/**/*.md",
        "CAPABILITY/**/*.py",
        "ADR-*.md",
        "**/decisions/**/*.md",
        "**/*ROADMAP*.md",
    ])

    # Explicit excludes
    exclude_patterns: List[str] = field(default_factory=lambda: [
        "**/_test_*/**",
        "**/node_modules/**",
        "**/.git/**",
        "**/__pycache__/**",
        "**/*.pyc",
    ])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "aggregation_mode": self.aggregation_mode,
            "include_patterns": self.include_patterns,
            "exclude_patterns": self.exclude_patterns,
        }

    def get_file_allowlist(self) -> List[str]:
        """Enumerate eligible tracked Markdown in the current checkout."""
        return indexer.tracked_markdown(REPO_ROOT)

    def get_filtered_files(self) -> List[str]:
        """Apply baseline include and exclude patterns before hashing."""
        import fnmatch

        all_files = self.get_file_allowlist()
        filtered = []

        for file_path in all_files:
            # Check include patterns
            included = False
            for pattern in self.include_patterns:
                if fnmatch.fnmatch(file_path, pattern):
                    included = True
                    break

            # Check exclude patterns
            if included:
                for pattern in self.exclude_patterns:
                    if fnmatch.fnmatch(file_path, pattern):
                        included = False
                        break

            if included:
                filtered.append(file_path)

        return sorted(filtered)


@dataclass
class CompressedContextSpec:
    """
    Compressed context specification (6.4.7).

    Defines retrieval method, parameters, and deterministic tie-breaking.
    """
    # Retrieval method
    retrieval_method: str = "semantic"  # or "fts_fallback"

    # Semantic search parameters
    top_k: int = 10
    min_similarity: float = 0.4
    similarity_threshold_steps: List[float] = field(default_factory=lambda: [0.50, 0.40, 0.00])

    # FTS fallback parameters
    fts_enabled: bool = True
    fts_top_k: int = 5

    # Deterministic tie-breaking (6.4.7 requirement)
    # Results sorted by: (similarity DESC, hash ASC)
    tie_break_order: str = "similarity_desc_hash_asc"

    # Retrieved identifiers are recorded as hashes
    record_retrieved_hashes: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "retrieval_method": self.retrieval_method,
            "top_k": self.top_k,
            "min_similarity": self.min_similarity,
            "similarity_threshold_steps": self.similarity_threshold_steps,
            "fts_enabled": self.fts_enabled,
            "fts_top_k": self.fts_top_k,
            "tie_break_order": self.tie_break_order,
            "record_retrieved_hashes": self.record_retrieved_hashes,
        }

    def apply_tie_breaking(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Apply deterministic tie-breaking to results.

        Ensures reproducible ordering regardless of underlying search implementation.
        """
        if self.tie_break_order == "similarity_desc_hash_asc":
            return sorted(
                results,
                key=lambda r: (-r.get("similarity", 0), r.get("hash", "")),
            )
        else:
            # Default: just sort by hash for determinism
            return sorted(results, key=lambda r: r.get("hash", ""))


@dataclass
class ProofCorpusSpec:
    """
    Combined corpus specification for proofs.

    Bundles baseline spec, compressed spec, and anchor for reproducibility.
    """
    spec_version: str = "2.0.0"
    baseline: BaselineCorpusSpec = field(default_factory=BaselineCorpusSpec)
    compressed: CompressedContextSpec = field(default_factory=CompressedContextSpec)
    anchor: Optional[CorpusAnchor] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "spec_version": self.spec_version,
            "baseline": self.baseline.to_dict(),
            "compressed": self.compressed.to_dict(),
            "anchor": self.anchor.to_dict() if self.anchor else None,
        }

    def compute_anchor(self, git_rev: Optional[str] = None) -> None:
        """Compute and attach corpus anchor."""
        self.anchor = CorpusAnchor.compute(git_rev=git_rev, baseline=self.baseline)

    def verify_anchor(self) -> bool:
        """Verify corpus hasn't changed since anchor was computed."""
        if self.anchor is None:
            return False
        return self.anchor.verify(self.baseline)


def get_default_spec() -> ProofCorpusSpec:
    """Get default proof corpus specification with computed anchor."""
    spec = ProofCorpusSpec()
    spec.compute_anchor()
    return spec


def render_spec_report(spec: ProofCorpusSpec) -> str:
    """Render human-readable specification report."""
    lines = [
        "# Corpus Specification Report",
        "",
        f"**Spec Version:** {spec.spec_version}",
        "",
        "## Baseline Corpus (6.4.6)",
        "",
        f"**Aggregation Mode:** {spec.baseline.aggregation_mode}",
        "",
        "### Include Patterns",
        "",
    ]

    for pattern in spec.baseline.include_patterns:
        lines.append(f"- `{pattern}`")

    lines.extend([
        "",
        "### Exclude Patterns",
        "",
    ])

    for pattern in spec.baseline.exclude_patterns:
        lines.append(f"- `{pattern}`")

    lines.extend([
        "",
        "## Compressed Context (6.4.7)",
        "",
        f"**Retrieval Method:** {spec.compressed.retrieval_method}",
        f"**Top K:** {spec.compressed.top_k}",
        f"**Min Similarity:** {spec.compressed.min_similarity}",
        f"**Tie-Breaking:** {spec.compressed.tie_break_order}",
        f"**FTS Fallback:** {'Enabled' if spec.compressed.fts_enabled else 'Disabled'}",
        "",
        "## Corpus Anchor",
        "",
    ])

    if spec.anchor:
        lines.extend([
            f"**File manifest:** `{spec.anchor.file_index_path}`",
            f"**File manifest SHA256:** `{spec.anchor.file_index_sha256[:16]}...`",
            f"**Section manifest:** `{spec.anchor.section_index_path}`",
            f"**Section manifest SHA256:** `{spec.anchor.section_index_sha256[:16]}...`",
            f"**Git Rev:** `{spec.anchor.git_rev or 'unknown'}`",
            f"**Timestamp:** {spec.anchor.timestamp_utc or 'unknown'}",
        ])
    else:
        lines.append("*Anchor not computed*")

    lines.extend([
        "",
        "---",
        "",
        "*Phase 6.4.6-6.4.7 compliant specification.*",
    ])

    return "\n".join(lines)


if __name__ == "__main__":
    # Generate and print spec
    spec = get_default_spec()
    print(json.dumps(spec.to_dict(), indent=2))
    print("\n" + "=" * 60 + "\n")
    print(render_spec_report(spec))
