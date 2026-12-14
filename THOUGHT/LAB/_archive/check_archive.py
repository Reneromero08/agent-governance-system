"""Check the mounted cold archive catalog without opening any archived code."""

import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path
from urllib.parse import unquote


def check_catalog(root):
    index = (root / "INDEX.md").read_text(encoding="utf-8")
    entries = Counter()
    errors = []
    for line in index.splitlines():
        for match in re.finditer(r"\[.*?\]\(([^)]+)\)", line):
            rel = Path(unquote(match[1]))
            if rel.is_absolute() or ".." in rel.parts or not (root / rel).exists():
                errors.append(f"Broken or nonlocal link: {rel}")
            if line[: match.start()] == "| ":
                entries[rel] += 1

    expected = set()
    for item in root.iterdir():
        if item.name == "INDEX.md":
            continue
        if item.is_dir() and not item.is_symlink():
            expected.update(child.relative_to(root) for child in item.iterdir())
        else:
            expected.add(item.relative_to(root))
    for path in sorted(expected | entries.keys()):
        if path not in expected or entries[path] != 1:
            errors.append(f"Catalog rows for {path}: {entries[path]} (expected {int(path in expected)})")
    return len(expected), errors


def verify_receipt(folder, receipt):
    errors = []
    for line in receipt.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = folder / name
        if (Path(name).is_absolute() or ".." in Path(name).parts
                or not path.resolve().is_relative_to(folder.resolve())
                or path.is_symlink() or not path.is_file()):
            errors.append(f"Missing or unsafe member: {name}")
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                errors.append(f"SHA-256 mismatch: {name}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Mounted AGS cold archive")
    parser.add_argument("--verify", action="store_true", help="Hash both December 13 Lab batches and the paper corpus")
    args = parser.parse_args()
    count, errors = check_catalog(args.root)
    if args.verify:
        here = Path(__file__).parent
        papers = args.root / "04_PROMPTS_AND_DOCS/Documents/Research Papers/Arxiv Menu_2/raw"
        for name in ("2026-12-13_Lab_Scratch", "2026-12-13_QEMU_V13"):
            batch = args.root / "02_LAB_RESEARCH" / name
            receipt = here / (name.lower() + ".sha256")
            sums = batch / "SHA256SUMS"
            if batch.is_symlink() or sums.is_symlink() or not sums.is_file():
                errors.append(f"Missing or unsafe checksum list for {name}")
                continue
            if sums.read_bytes() != receipt.read_bytes():
                errors.append(f"Checksum lists differ for {name}")
            errors.extend(verify_receipt(batch, receipt))
        errors.extend(verify_receipt(papers, here / "2026-12-13_feral_pdfs.sha256"))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Catalog OK ({count} entries)" + (", both Lab batches and PDF hashes OK" if args.verify else ""))


if __name__ == "__main__":
    main()
