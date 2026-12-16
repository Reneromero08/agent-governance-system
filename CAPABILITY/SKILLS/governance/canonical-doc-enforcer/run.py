#!/usr/bin/env python3
"""
Canonical Document Enforcer Skill

Validates and fixes canonical filename and metadata standards for human-facing
markdown documentation (LAW/CANON/POLICY/DOCUMENT_POLICY.md).

Supports both:
  - CLI mode: python run.py --mode validate|fix|report [--file ...] [--staged-only] [--dry-run] [--output ...]
  - Skill runner mode: python run.py <input.json> <output.json>

Exit Codes:
    0 - Success (all documents canonical)
    1 - Violations found (validate mode)
    2 - Fix operation failed
    3 - Invalid arguments
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter
from CAPABILITY.PRIMITIVES.write_firewall import FirewallViolation

# Exempted directory prefixes (repo-relative POSIX paths)
EXEMPTIONS = [
    "LAW/CANON",
    "LAW/CONTEXT",
    "LAW/SCHEMAS",
    "LAW/CONTRACTS/_runs",
    "LAW/CONTRACTS/fixtures",
    "CAPABILITY",
    "NAVIGATION",
    "MEMORY/ARCHIVE",
    "INBOX/prompts",
    "THOUGHT/LAB",
    "THOUGHT/research",
    "DIRECTION",
    "docs",
    ".github",
    "BUILD",
    ".git",
    ".venv",
    ".venv-linux",
    "node_modules",
]

# Exempted filenames
EXEMPTED_FILES = {
    "README.md",
    "AGENTS.md",
    "AGS_ROADMAP_V4.md",
    "CHANGELOG.md",
    "SKILL.md",
    "IMPLEMENTATION.md",
    "QUICKSTART.md",
    "SPEC.md",
    "CONFIG.md",
    "GUIDE.md",
    "INBOX.md",
    "git-transport.md",
}

CANONICAL_PATTERN = re.compile(r"^(\d{2})-(\d{2})-(\d{4})-(\d{2})-(\d{2})_(.+)\.md$")
HASH_LINE_RE = re.compile(r"<!--\s*CONTENT_HASH:\s*([a-f0-9]{64})\s*-->\n*", re.IGNORECASE)

REQUIRED_FIELDS = [
    "uuid",
    "title",
    "section",
    "bucket",
    "author",
    "priority",
    "created",
    "modified",
    "status",
    "summary",
    "tags",
]


def is_exempted(file_path: Path, repo_root: Path) -> bool:
    """Check if file is exempted from canonical enforcement (cross-platform POSIX check)."""
    if file_path.name == "LICENSE":
        return file_path.parent.resolve() != repo_root.resolve()
    if file_path.name in EXEMPTED_FILES:
        return True
    try:
        rel_posix = file_path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return False
    for exemption in EXEMPTIONS:
        ex = exemption.strip("/")
        if rel_posix == ex or rel_posix.startswith(ex + "/"):
            return True
    return False


def is_canonical_filename(filename: str) -> bool:
    return bool(CANONICAL_PATTERN.match(filename))


def parse_canonical_filename(filename: str) -> Optional[Dict[str, str]]:
    match = CANONICAL_PATTERN.match(filename)
    if not match:
        return None
    mm, dd, yyyy, hh, min_, title = match.groups()
    return {
        "month": mm,
        "day": dd,
        "year": yyyy,
        "hour": hh,
        "minute": min_,
        "title": title,
        "timestamp": f"{mm}-{dd}-{yyyy}-{hh}-{min_}",
    }


def extract_yaml_frontmatter(content: str) -> Tuple[Optional[Dict[str, Any]], str]:
    lines = content.split("\n")
    if not lines or lines[0].strip() != "---":
        return None, content
    yaml_end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            yaml_end = i
            break
    if yaml_end is None:
        return None, content
    yaml_content = "\n".join(lines[1:yaml_end])
    remaining_content = "\n".join(lines[yaml_end + 1 :])
    try:
        metadata = yaml.safe_load(yaml_content)
        if not isinstance(metadata, dict):
            return None, content
        return metadata, remaining_content
    except yaml.YAMLError:
        return None, content


def compute_body_hash(remaining_after_yaml: str) -> str:
    """Compute canonical SHA-256 of body after CONTENT_HASH marker (leading blank lines normalized)."""
    body = HASH_LINE_RE.sub("", remaining_after_yaml, count=1).lstrip("\n")
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def extract_content_hash(content: str) -> Optional[str]:
    match = HASH_LINE_RE.search(content)
    return match.group(1).lower() if match else None


def _parse_created_dt(val: Any) -> Optional[datetime]:
    if isinstance(val, datetime):
        return val
    if isinstance(val, date):
        return datetime(val.year, val.month, val.day)
    if isinstance(val, str):
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
            try:
                return datetime.strptime(val.strip(), fmt)
            except ValueError:
                continue
    return None


def license_staged(repo_root: Path) -> bool:
    """Include staged deletions and renames as well as content edits."""
    result = subprocess.run(
        ["git", "diff", "--cached", "--quiet", "--", "LICENSE"],
        cwd=repo_root, capture_output=True,
    )
    return result.returncode != 0


def validate_license(repo_root: Path, *, staged: bool = False) -> List[str]:
    """Validate the root license without Markdown naming or frontmatter rules."""
    try:
        if staged:
            content = subprocess.run(
                ["git", "show", ":LICENSE"], cwd=repo_root, capture_output=True,
                check=True, encoding="utf-8",
            ).stdout
        else:
            path = repo_root / "LICENSE"
            if path.is_symlink() or not path.is_file():
                return ["Expected a regular license file"]
            content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError, subprocess.CalledProcessError):
        return ["Missing or unreadable license file"]

    first, _, body = content.partition("\n")
    marker = HASH_LINE_RE.fullmatch(first)
    if not marker or re.search(r"<!--\s*CONTENT_HASH:", body, re.IGNORECASE):
        return ["Expected a single SHA-256 CONTENT_HASH on the first line"]
    if not body.strip():
        return ["Empty license body"]
    expected = compute_body_hash(content)
    if marker.group(1).lower() != expected:
        return [f"CONTENT_HASH mismatch (expected {expected})"]
    return []


def validate_file(file_path: Path, repo_root: Path, *, staged: bool = False) -> List[str]:
    """Validate a single file for canonical compliance."""
    if file_path.name == "LICENSE":
        if is_exempted(file_path, repo_root):
            return []
        return validate_license(repo_root, staged=staged)
    violations: List[str] = []

    if not is_canonical_filename(file_path.name):
        violations.append("Invalid filename (missing MM-DD-YYYY-HH-MM_TITLE.md format)")

    try:
        content = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        return [f"Cannot read file: {exc}"]

    metadata, remaining = extract_yaml_frontmatter(content)
    if metadata is None:
        violations.append("Missing or invalid YAML frontmatter")
    else:
        for field in REQUIRED_FIELDS:
            if field not in metadata:
                violations.append(f"Missing required field: {field}")
        if "uuid" in metadata:
            try:
                uuid.UUID(str(metadata["uuid"]))
            except ValueError:
                violations.append(f"Invalid RFC 4122 UUID: {metadata['uuid']!r}")

    stored_hash = extract_content_hash(remaining)
    if stored_hash is None:
        violations.append("Missing content hash")
    else:
        computed_hash = compute_body_hash(remaining)
        if stored_hash != computed_hash:
            violations.append(f"Content hash mismatch (stored={stored_hash[:12]}..., computed={computed_hash[:12]}...)")

    if metadata and is_canonical_filename(file_path.name):
        parsed = parse_canonical_filename(file_path.name)
        if parsed and "created" in metadata:
            created_dt = _parse_created_dt(metadata["created"])
            if created_dt is None:
                violations.append(f"Invalid created timestamp format in YAML: {metadata['created']!r}")
            else:
                filename_ts = f"{parsed['month']}-{parsed['day']}-{parsed['year']}-{parsed['hour']}-{parsed['minute']}"
                created_ts = created_dt.strftime("%m-%d-%Y-%H-%M")
                if filename_ts != created_ts:
                    violations.append(f"Timestamp mismatch: filename={filename_ts}, yaml={created_ts}")

    return violations


def generate_canonical_filename(file_path: Path, metadata: Optional[Dict[str, Any]] = None) -> str:
    dt = _parse_created_dt(metadata.get("created")) if metadata and "created" in metadata else None
    if dt is None:
        dt = datetime.fromtimestamp(file_path.stat().st_mtime)
    timestamp = dt.strftime("%m-%d-%Y-%H-%M")
    stem = re.sub(r"^\d{2}-\d{2}-\d{4}-\d{2}-\d{2}_", "", file_path.stem)
    title = re.sub(r"[^A-Z0-9_]", "_", stem.upper().replace(" ", "_").replace("-", "_"))
    title = re.sub(r"_+", "_", title).strip("_") or "UNTITLED"
    return f"{timestamp}_{title}.md"


def generate_yaml_frontmatter(file_path: Path, repo_root: Path, existing_metadata: Optional[Dict[str, Any]] = None) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    unknown_uuid = "00000000-0000-0000-0000-000000000000"
    try:
        rel_posix = file_path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        rel_posix = file_path.name

    if "report" in rel_posix.lower():
        section = "report"
    elif "research" in rel_posix.lower():
        section = "research"
    elif "roadmap" in rel_posix.lower():
        section = "roadmap"
    else:
        section = "guide"

    parts = Path(rel_posix).parts
    bucket = f"{parts[0]}/{parts[1]}" if len(parts) >= 3 else "inbox/general"
    default_title = file_path.stem.replace("_", " ").title()
    ex = existing_metadata or {}

    created_val = ex.get("created", now_str)
    if isinstance(created_val, datetime):
        created_val = created_val.strftime("%Y-%m-%d %H:%M")

    metadata = {
        "uuid": str(ex.get("uuid", unknown_uuid)),
        "title": ex.get("title", default_title),
        "section": ex.get("section", section),
        "bucket": ex.get("bucket", bucket),
        "author": ex.get("author", "System"),
        "priority": ex.get("priority", "Medium"),
        "created": str(created_val),
        "modified": now_str,
        "status": ex.get("status", "Complete"),
        "summary": ex.get("summary", "Document summary"),
        "tags": ex.get("tags", []),
    }
    return yaml.dump(metadata, default_flow_style=False, sort_keys=False)


def fix_file(file_path: Path, repo_root: Path, dry_run: bool = False, writer: Optional[GuardedWriter] = None) -> Dict[str, Any]:
    if not writer:
        raise ValueError("GuardedWriter is required for fix operations")

    result: Dict[str, Any] = {
        "file": file_path.resolve().relative_to(repo_root.resolve()).as_posix(),
        "actions": [],
        "success": True,
        "error": None,
    }
    if file_path.name == "LICENSE":
        result.update(success=False, error="License text and hashes require manual review")
        return result
    try:
        content = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        result["success"] = False
        result["error"] = f"Cannot read file: {exc}"
        return result

    metadata, remaining = extract_yaml_frontmatter(content)
    new_filename = generate_canonical_filename(file_path, metadata)

    if file_path.name != new_filename:
        result["actions"].append(f"Rename: {file_path.name} -> {new_filename}")
        if not dry_run:
            new_path = file_path.with_name(new_filename)
            if new_path.exists():
                result["success"] = False
                result["error"] = f"Target filename already exists: {new_filename}"
                return result
            src_rel = file_path.resolve().relative_to(repo_root.resolve())
            dst_rel = new_path.resolve().relative_to(repo_root.resolve())
            writer.safe_rename(src_rel, dst_rel)
            file_path = new_path

    yaml_content = generate_yaml_frontmatter(file_path, repo_root, metadata)
    result["actions"].append("Add YAML frontmatter" if metadata is None else "Update YAML frontmatter")
    body_source = content if metadata is None else remaining
    body_clean = HASH_LINE_RE.sub("", body_source, count=1).lstrip("\n")
    content_hash = hashlib.sha256(body_clean.encode("utf-8")).hexdigest()
    new_content = f"---\n{yaml_content}---\n<!-- CONTENT_HASH: {content_hash} -->\n\n{body_clean}"
    result["actions"].append("Update content hash")

    if not dry_run:
        rel_path = file_path.resolve().relative_to(repo_root.resolve())
        writer.write_auto(rel_path.as_posix(), new_content)
    return result


def get_staged_markdown_files(repo_root: Path) -> List[Path]:
    res = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=AM"],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    files: List[Path] = []
    for line in res.stdout.splitlines():
        line = line.strip()
        if line.endswith(".md"):
            p = (repo_root / line).resolve()
            if p.exists():
                files.append(p)
    return files


def _target_path(path: Path) -> Path:
    # A symlink at the root license path must fail validation, even if its
    # destination would normally be exempt from document checks.
    if path.name == "LICENSE":
        return path.parent.resolve() / path.name
    return path.resolve()


def _run_contract_mode(input_path: Path, output_path: Path) -> int:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    mode = payload.get("mode", "validate")
    target_file = payload.get("file")
    if target_file:
        files = [_target_path(PROJECT_ROOT / target_file)]
    else:
        inbox_dir = PROJECT_ROOT / "INBOX"
        files = sorted(p for p in inbox_dir.glob("*.md") if not is_exempted(p, PROJECT_ROOT)) if inbox_dir.exists() else []
        files.append(PROJECT_ROOT / "LICENSE")

    violations_by_file: Dict[str, List[str]] = {}
    for fp in files:
        if not fp.exists():
            violations_by_file[str(target_file or fp.name)] = ["File not found"]
            continue
        v = validate_file(fp, PROJECT_ROOT)
        if v:
            violations_by_file[fp.relative_to(PROJECT_ROOT).as_posix()] = v

    result = {
        "mode": mode,
        "checked_files": len(files),
        "violation_count": sum(len(v) for v in violations_by_file.values()),
        "violations": violations_by_file,
        "ok": len(violations_by_file) == 0,
    }
    writer = GuardedWriter(
        PROJECT_ROOT,
        tmp_roots=["LAW/CONTRACTS/_runs/_tmp"],
        durable_roots=["LAW/CONTRACTS/_runs", "CAPABILITY/SKILLS"],
    )
    writer.open_commit_gate()
    rel_out = output_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    writer.mkdir_auto(str(Path(rel_out).parent))
    writer.write_auto(rel_out, json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["ok"] else 1


def main(argv: Optional[List[str]] = None) -> int:
    args_list = sys.argv[1:] if argv is None else argv
    # Contract-style invocation: run.py <input.json> <output.json>
    if len(args_list) == 2 and not args_list[0].startswith("-") and args_list[0].endswith(".json"):
        return _run_contract_mode(Path(args_list[0]), Path(args_list[1]))

    parser = argparse.ArgumentParser(description="Canonical Document Enforcer")
    parser.add_argument("--mode", choices=["validate", "fix", "report"], required=True)
    parser.add_argument("--file", help="Specific file to process")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be done")
    parser.add_argument("--output", help="Output directory for reports")
    parser.add_argument("--staged-only", action="store_true", help="Only check staged files (for pre-commit)")
    args = parser.parse_args(args_list)

    writer = GuardedWriter(
        PROJECT_ROOT,
        tmp_roots=["LAW/CONTRACTS/_runs/_tmp"],
        durable_roots=["INBOX", "MEMORY", "LAW/CONTRACTS/_runs"],
    )
    if args.mode in ("fix", "report"):
        writer.open_commit_gate()

    if args.file:
        files = [_target_path(Path(args.file))]
    elif args.staged_only:
        files = get_staged_markdown_files(PROJECT_ROOT)
        if args.mode != "fix" and license_staged(PROJECT_ROOT):
            files.append(PROJECT_ROOT / "LICENSE")
    else:
        inbox_dir = PROJECT_ROOT / "INBOX"
        files = sorted(inbox_dir.rglob("*.md")) if inbox_dir.exists() else []
        if args.mode != "fix":
            files.append(PROJECT_ROOT / "LICENSE")

    files = [f for f in files if not is_exempted(f, PROJECT_ROOT)]

    if args.mode == "validate":
        violations_found = False
        for file_path in files:
            violations = validate_file(file_path, PROJECT_ROOT, staged=args.staged_only)
            if violations:
                violations_found = True
                print(f"[VIOLATION] {file_path.relative_to(PROJECT_ROOT).as_posix()}")
                for v in violations:
                    print(f"  - {v}")
        return 1 if violations_found else 0

    if args.mode == "fix":
        if any(f.name == "LICENSE" for f in files):
            print("[ERROR] LICENSE is validation-only. Review its text and hash manually.")
            return 2
        results = []
        for file_path in files:
            res = fix_file(file_path, PROJECT_ROOT, args.dry_run, writer=writer)
            results.append(res)
            prefix = "[DRY-RUN]" if args.dry_run else "[FIXED]"
            if res["success"]:
                print(f"{prefix} {res['file']}")
                for action in res["actions"]:
                    print(f"  - {action}")
            else:
                print(f"[ERROR] {res['file']}: {res['error']}")

        receipt_dir = "LAW/CONTRACTS/_runs/canonical-doc-enforcer"
        writer.mkdir_auto(receipt_dir)
        writer.write_auto(f"{receipt_dir}/fix_receipt.json", json.dumps(results, indent=2))
        return 0 if all(r["success"] for r in results) else 2

    # report mode
    total = len(files)
    compliant = sum(1 for f in files if not validate_file(f, PROJECT_ROOT, staged=args.staged_only))
    report = {
        "timestamp": datetime.now().isoformat(),
        "total_files": total,
        "compliant_files": compliant,
        "non_compliant_files": total - compliant,
        "compliance_rate": f"{(compliant / total * 100):.1f}%" if total > 0 else "N/A",
    }
    print(json.dumps(report, indent=2))
    if args.output:
        output_dir = Path(args.output).resolve()
        try:
            rel_output = output_dir.relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            print(f"Error: Output directory {output_dir} must be within repository for guarded write.")
            return 1
        ts = datetime.now().strftime("%m-%d-%Y-%H-%M")
        rel_report = f"{rel_output}/{ts}_CANONICAL_COMPLIANCE_REPORT.json"
        writer.mkdir_auto(rel_output)
        writer.write_auto(rel_report, json.dumps(report, indent=2))
        print(f"\nReport saved to: {rel_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
