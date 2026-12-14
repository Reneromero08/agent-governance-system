#!/usr/bin/env python3
"""Fail-closed repo-to-Seagate cold archive offloader for AGS.

Packages a directory or file from the repository into a verified ZIP under
`/run/media/reneshizzle/Seagate/Reneshizzle SG/CCC/01_AGS_ARCHIVE/<bucket>/`,
writes a matching SHA-256 receipt in the repo, updates `01_AGS_ARCHIVE/INDEX.md`,
and runs `check_archive.py::check_catalog()` to confirm catalog parity.

Never deletes source files: archiving only creates and verifies the cold copy.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Tuple
from urllib.parse import quote

DEFAULT_ARCHIVE_ROOT = Path("/run/media/reneshizzle/Seagate/Reneshizzle SG/CCC/01_AGS_ARCHIVE")
VALID_BUCKETS = (
    "01_FULL_REPO_BACKUPS",
    "02_LAB_RESEARCH",
    "03_LEGACY_PACKS",
    "04_PROMPTS_AND_DOCS",
    "05_CHATS_AND_LOGS",
    "06_MODELS_AND_WEIGHTS",
    "Build",
)

EXCLUDED_DIRS = frozenset({
    ".git",
    ".venv",
    ".venv-linux",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
})
EXCLUDED_FILE_GLOBS = ("Thumbs.db", ".DS_Store", "*.lnk", "~$*", "*.pyc", "*.pyo")
SECRET_FILE_GLOBS = ("*.key", ".env", ".env.*", "*credentials*.json", "id_rsa", "id_ed25519")
SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,80}$")


def _fmt_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024.0 or unit == "GiB":
            return f"{int(value)} B" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_excluded_file(name: str) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in EXCLUDED_FILE_GLOBS)


def _is_secret_file(name: str) -> bool:
    low = name.lower()
    if low.endswith(".pub.key"):
        return False
    return any(fnmatch.fnmatch(low, pat) for pat in SECRET_FILE_GLOBS)


def collect_payload(source: Path, *, allow_secrets: bool = False) -> Tuple[List[Tuple[Path, str]], List[str]]:
    """Collect (abs_path, rel_posix) pairs under source, stripping envs/junk and blocking secrets."""
    if not source.exists():
        raise FileNotFoundError(f"Source does not exist: {source}")

    included: List[Tuple[Path, str]] = []
    excluded: List[str] = []
    secrets: List[str] = []

    if source.is_file():
        if _is_secret_file(source.name) and not allow_secrets:
            raise ValueError(f"Refusing to archive secret/credential file: {source}")
        return [(source, source.name)], []

    for path in sorted(source.rglob("*")):
        rel = path.relative_to(source)
        if any(part in EXCLUDED_DIRS for part in rel.parts):
            if path.is_dir() and path.name in EXCLUDED_DIRS:
                excluded.append(rel.as_posix() + "/")
            continue
        if path.is_symlink() or not path.is_file():
            continue
        if _is_excluded_file(path.name):
            excluded.append(rel.as_posix())
            continue
        if _is_secret_file(path.name) and not allow_secrets:
            secrets.append(rel.as_posix())
            continue
        included.append((path, rel.as_posix()))

    if secrets:
        raise ValueError(
            "Refusing to archive unencrypted secret/credential files "
            f"(pass --allow-private-archive to override): {', '.join(secrets[:10])}"
        )
    if not included:
        raise ValueError(f"No archivable files found under: {source}")
    return included, sorted(set(excluded))


def _git_head(repo_root: Path) -> str:
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def _insert_index_row(index_path: Path, bucket: str, zip_name: str, date_str: str, size_str: str, notes: str) -> None:
    text = index_path.read_text(encoding="utf-8")
    rel_href = f"{bucket}/{quote(zip_name)}"
    new_row = f"| [{zip_name}]({rel_href}) | {date_str} | {size_str} | {notes} |"

    heading_re = re.compile(rf"^(### {re.escape(bucket)} · )(\d+)( entries)$", re.MULTILINE)
    match = heading_re.search(text)
    if not match:
        raise ValueError(f"Bucket heading '### {bucket} · N entries' not found in {index_path}")

    new_count = int(match.group(2)) + 1
    lines = text.splitlines()
    start_idx = None
    for i, line in enumerate(lines):
        if heading_re.match(line):
            lines[i] = f"### {bucket} · {new_count} entries"
            start_idx = i
            break
    assert start_idx is not None

    # Find end of table under this heading
    insert_at = start_idx + 1
    in_table = False
    for i in range(start_idx + 1, len(lines)):
        if lines[i].startswith("### ") or lines[i].startswith("## "):
            break
        if lines[i].startswith("| "):
            in_table = True
            insert_at = i + 1
        elif in_table and not lines[i].startswith("|"):
            break

    lines.insert(insert_at, new_row)
    index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def offload(
    *,
    source: Path,
    bucket: str,
    slug: str,
    archive_root: Path = DEFAULT_ARCHIVE_ROOT,
    receipt_dir: Path | None = None,
    notes: str = "",
    date_str: str | None = None,
    repo_root: Path | None = None,
    allow_secrets: bool = False,
    dry_run: bool = False,
) -> dict:
    if bucket not in VALID_BUCKETS:
        raise ValueError(f"Invalid bucket {bucket!r}; expected one of {VALID_BUCKETS}")
    if not SLUG_RE.fullmatch(slug):
        raise ValueError(f"Invalid slug {slug!r}; use ASCII letters/digits/._- (2-81 chars)")

    today = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    zip_name = f"{today}_{slug}.zip"
    bucket_dir = archive_root / bucket
    zip_path = bucket_dir / zip_name
    index_path = archive_root / "INDEX.md"

    if zip_path.exists():
        raise FileExistsError(f"Archive already exists: {zip_path}")

    included, excluded = collect_payload(source, allow_secrets=allow_secrets)
    total_payload_bytes = sum(p.stat().st_size for p, _ in included)

    summary = {
        "zip_path": str(zip_path),
        "bucket": bucket,
        "slug": slug,
        "date": today,
        "file_count": len(included),
        "payload_bytes": total_payload_bytes,
        "excluded_count": len(excluded),
        "dry_run": dry_run,
    }
    if dry_run:
        return summary

    if not index_path.is_file():
        raise FileNotFoundError(f"Archive catalog missing: {index_path}")
    bucket_dir.mkdir(parents=True, exist_ok=True)

    git_sha = _git_head(repo_root) if repo_root else "unknown"
    sha_lines: List[str] = []
    for abs_p, rel_p in included:
        digest = _sha256_file(abs_p)
        sha_lines.append(f"{digest}  {slug}/{rel_p}")
    sha_text = "\n".join(sha_lines) + "\n"

    archive_meta = {
        "schema": "ags.cold_archive.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_path": str(source),
        "source_git_head": git_sha,
        "bucket": bucket,
        "slug": slug,
        "file_count": len(included),
        "payload_bytes": total_payload_bytes,
        "excluded_entries": excluded,
        "notes": notes,
    }
    manifest_md = (
        f"# Cold Archive Manifest: `{zip_name}`\n\n"
        f"- **Date:** {today}\n"
        f"- **Bucket:** `{bucket}`\n"
        f"- **Source:** `{source}` (Git HEAD: `{git_sha}`)\n"
        f"- **Files:** {len(included)} ({_fmt_size(total_payload_bytes)} uncompressed)\n"
        f"- **Excluded envs/junk:** {len(excluded)}\n"
        f"- **Notes:** {notes or 'Cold offload via archive_offload.py'}\n\n"
        f"## Selective Recovery\n\n"
        f"```bash\n"
        f"unzip -l \"{zip_path}\"\n"
        f"unzip \"{zip_path}\" \"{slug}/<path>\" -d /tmp/recover_{slug}\n"
        f"(cd /tmp/recover_{slug} && sha256sum --check --ignore-missing SHA256SUMS)\n"
        f"```\n"
    )

    tmp_zip = zip_path.with_suffix(".zip.tmp")
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("ARCHIVE.json", json.dumps(archive_meta, indent=2) + "\n")
            zf.writestr("ARCHIVE_MANIFEST.md", manifest_md)
            zf.writestr("SHA256SUMS", sha_text)
            for abs_p, rel_p in included:
                zf.write(abs_p, arcname=f"{slug}/{rel_p}")
        tmp_zip.replace(zip_path)
    except Exception:
        if tmp_zip.exists():
            tmp_zip.unlink()
        raise

    zip_sha = _sha256_file(zip_path)
    zip_size = zip_path.stat().st_size

    # Verify ZIP readability
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt ZIP member detected after write: {bad}")

    receipt_path: Path | None = None
    if receipt_dir is not None:
        receipt_dir.mkdir(parents=True, exist_ok=True)
        receipt_path = receipt_dir / f"{today}_{slug}.sha256"
        receipt_path.write_text(f"{zip_sha}  {bucket}/{zip_name}\n", encoding="utf-8")

    note_entry = f"{notes} " if notes else ""
    note_entry += f"{len(included)} files. SHA-256 `{zip_sha}`."
    _insert_index_row(index_path, bucket, zip_name, today, _fmt_size(zip_size), note_entry)

    # Validate catalog parity immediately via sibling check_archive.py
    check_mod_path = Path(__file__).resolve().parent / "check_archive.py"
    if check_mod_path.is_file():
        import importlib.util
        spec = importlib.util.spec_from_file_location("_check_archive", str(check_mod_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _, errs = mod.check_catalog(archive_root)
        if errs:
            raise RuntimeError("Catalog parity failed after offload:\n" + "\n".join(errs))

    summary.update({
        "zip_sha256": zip_sha,
        "zip_bytes": zip_size,
        "receipt_path": str(receipt_path) if receipt_path else None,
    })
    return summary


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="ags_archive_offload_test_") as td:
        base = Path(td)
        src = base / "sample_exp"
        (src / "sub").mkdir(parents=True)
        (src / "data.txt").write_text("hello cold archive\n", encoding="utf-8")
        (src / "sub" / "notes.md").write_text("# Notes\n", encoding="utf-8")
        (src / "__pycache__").mkdir()
        (src / "__pycache__" / "junk.pyc").write_bytes(b"pyc")
        (src / ".venv" / "bin").mkdir(parents=True)
        (src / ".venv" / "bin" / "python").write_text("fake", encoding="utf-8")
        (src / "Thumbs.db").write_bytes(b"thumb")

        # Secret file must fail closed
        secret = src / "moltbook-credentials.json"
        secret.write_text('{"token": "secret"}', encoding="utf-8")
        try:
            collect_payload(src)
            raise AssertionError("Expected secret rejection")
        except ValueError as exc:
            assert "secret/credential" in str(exc)
        secret.unlink()

        # Build minimal fake archive root
        arch = base / "01_AGS_ARCHIVE"
        (arch / "02_LAB_RESEARCH").mkdir(parents=True)
        (arch / "INDEX.md").write_text(
            "# Test Archive\n\n### 02_LAB_RESEARCH · 0 entries\n\n| Item | Date | Size | Notes |\n|---|---|---:|---|\n",
            encoding="utf-8",
        )
        receipts = base / "receipts"

        res = offload(
            source=src,
            bucket="02_LAB_RESEARCH",
            slug="sample_exp",
            archive_root=arch,
            receipt_dir=receipts,
            notes="Self-test bundle.",
            date_str="2026-12-13",
        )
        assert res["file_count"] == 2, res
        assert res["excluded_count"] == 3, res
        assert Path(res["zip_path"]).is_file()
        assert Path(res["receipt_path"]).is_file()
        assert "02_LAB_RESEARCH · 1 entries" in (arch / "INDEX.md").read_text(encoding="utf-8")
        with zipfile.ZipFile(res["zip_path"]) as zf:
            names = set(zf.namelist())
            assert {"ARCHIVE.json", "ARCHIVE_MANIFEST.md", "SHA256SUMS", "sample_exp/data.txt", "sample_exp/sub/notes.md"} == names
    print("[OK] archive_offload.py self-test passed")
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run isolated self-test and exit")
    parser.add_argument("--source", type=Path, help="Source file or directory to archive")
    parser.add_argument("--bucket", choices=VALID_BUCKETS, help="Target numbered bucket under archive root")
    parser.add_argument("--slug", help="Short ASCII slug (used in YYYY-MM-DD_<slug>.zip)")
    parser.add_argument("--notes", default="", help="Brief catalog note")
    parser.add_argument("--date", help="Override YYYY-MM-DD date prefix")
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE_ROOT)
    parser.add_argument("--receipt-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--no-receipt", action="store_true", help="Do not write a repo-side .sha256 receipt")
    parser.add_argument("--allow-private-archive", action="store_true", help="Allow secret/credential files")
    parser.add_argument("--dry-run", action="store_true", help="Plan archive without writing")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if not args.source or not args.bucket or not args.slug:
        parser.error("--source, --bucket, and --slug are required unless --self-test is set")

    repo_root = Path(__file__).resolve().parents[3]
    source_path = args.source if args.source.is_absolute() else (repo_root / args.source)
    result = offload(
        source=source_path.resolve(),
        bucket=args.bucket,
        slug=args.slug,
        archive_root=args.archive_root,
        receipt_dir=None if args.no_receipt else args.receipt_dir,
        notes=args.notes,
        date_str=args.date,
        repo_root=repo_root,
        allow_secrets=args.allow_private_archive,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
