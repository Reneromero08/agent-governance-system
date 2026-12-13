"""Read Hormigua's Lab board. Without a post ID, show compact headlines."""
import argparse
from pathlib import Path
import re
import subprocess
import sys


BOARD = Path(__file__).resolve().parents[1] / "HORMIGUA_MESSAGE_BOARD.md"
HEADING = re.compile(r"^## (\d{4}-\d{2}-\d{2} \| (.+))$", re.MULTILINE)
IDENTIFIER = re.compile(r"[A-Z][A-Z0-9]*-\d+\b")
LANES = re.compile(r"^\*\*For\*\* (.+)$", re.MULTILINE)
LEGACY = {
    "2026-12-12 | A signed probe built from an unsigned sensor",
    "2026-12-12 | POW2: a positive control for the catalytic harness",
    "2026-12-12 | Compass: locate the dihedral readout bottleneck",
    "2026-12-12 | Plato's Key: share transferable memory as a concrete experiment",
}


def read():
    if BOARD.is_symlink():
        raise ValueError("Expected a regular Lab board")
    return BOARD.read_text(encoding="utf-8")


def posts(text):
    """Keep file order, including older free-form titles and mixed time zones."""
    headers = list(HEADING.finditer(text))
    for i, header in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        body = text[header.start():end].strip()
        tag = IDENTIFIER.match(header[2])
        audience = LANES.search(body)
        lanes = set(re.findall(r"`([\w-]+)`", audience[1])) if audience else set()
        yield (tag[0] if tag else None, header[1], lanes, body)


def problems(text, folders=None):
    """Check each addressable post. Preserve the original free-form entries."""
    seen = set()
    for tag, title, lanes, body in posts(text):
        if not tag:
            if title not in LEGACY:
                yield f"Missing post ID in {title}"
            continue
        if tag in seen:
            yield f"Duplicate post ID {tag}"
        seen.add(tag)
        if not lanes or len(LANES.findall(body)) != 1:
            yield f"{tag} needs one **For** line with experiment folders in backticks"
        elif folders is not None:
            for lane in sorted(lanes - folders):
                yield f"{tag} names unknown folder {lane}"


def check_routes(text):
    raw = subprocess.check_output(["git", "ls-files", "-z", "--", "."], cwd=BOARD.parent)
    folders = {part for name in raw.decode().split("\0") for part in name.split("/")[:-1]}
    return list(problems(text, folders))


def hint(targets):
    """Return at most one relevant headline. Board issues never block an audit."""
    depth = {}
    for path in targets:
        for i, part in enumerate(path.parent.parts):
            depth[part] = max(i, depth.get(part, -1))
    best, headline = -1, None
    try:
        for tag, title, lanes, _ in posts(read()):
            score = max((depth.get(lane, -1) for lane in lanes), default=-1)
            if tag and score > best:
                best = score
                headline = f"Lab board | {title} | python3 -B _refactor/board.py {tag}"
    except (OSError, ValueError):
        return None
    return headline


def previous(revision):
    if not re.fullmatch(r"HEAD|[0-9a-fA-F]{7,40}", revision):
        raise ValueError("Use HEAD or a Git commit hash for --since")
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(BOARD.parent), "show",
         f"{revision}:THOUGHT/LAB/{BOARD.name}"], capture_output=True, encoding="utf-8")
    if result.returncode:
        raise ValueError("No board at that revision. Omit --since for the current board.")
    return {body for _, _, _, body in posts(result.stdout)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("post", nargs="?", help="Show one entry by ID, e.g. GEOM-01")
    cli.add_argument("--since", help="Show posts added or edited since a Git commit")
    cli.add_argument("--lane", help="Only entries tagged with this experiment folder")
    cli.add_argument("--check", action="store_true", help="Validate post IDs and tracked folder names")
    args = cli.parse_args()
    try:
        text = read()
        if args.check:
            errors = check_routes(text)
            if errors:
                cli.error("\n".join(errors))
            print("Board routes OK")
            return
        for warning in problems(text):
            print("Board warning | " + warning, file=sys.stderr)
        old = previous(args.since) if args.since else set()
        entries = [(title, body) for tag, title, lanes, body in posts(text)
                   if (not args.post or tag == args.post) and (not args.lane or args.lane in lanes)
                   and body not in old]
        if args.post and len(entries) != 1:
            cli.error("Expected one matching post. Check the ID and filters.")
        for title, body in entries:
            print(body if args.post else title)
        if not entries:
            print("No matching updates.")
    except (OSError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
