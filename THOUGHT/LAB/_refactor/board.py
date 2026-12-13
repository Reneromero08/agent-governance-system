"""Read Hormigua's Lab board. Without a post ID, show compact headlines."""
import argparse
from pathlib import Path
import re
import subprocess


BOARD = Path(__file__).resolve().parents[1] / "HORMIGUA_MESSAGE_BOARD.md"
HEADING = re.compile(r"^## (\d{4}-\d{2}-\d{2} \| (.+))$", re.MULTILINE)
IDENTIFIER = re.compile(r"[A-Z][A-Z0-9]*-\d+\b")
LANES = re.compile(r"^\*\*For\*\* (.+)$", re.MULTILINE)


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


def hint(targets):
    """Return at most one relevant headline. Board issues never block an audit."""
    folders = {part for path in targets for part in path.parent.parts}
    try:
        for tag, title, lanes, _ in posts(read()):
            if tag and folders.intersection(lanes):
                return f"Lab board | {title} | python3 -B _refactor/board.py {tag}"
    except (OSError, ValueError):
        return None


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
    args = cli.parse_args()
    try:
        old = previous(args.since) if args.since else set()
        entries = [(title, body) for tag, title, lanes, body in posts(read())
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
