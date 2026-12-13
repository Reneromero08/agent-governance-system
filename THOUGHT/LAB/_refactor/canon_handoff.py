"""Check the historical @C dictionary against its original and current contexts.

Read only. Never substitute a different revision of a document at the same path.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parents[1]
TABLE = LAB / "FORMULA/_lib/spc/canon_symbol/canon_symbol_table.json"
PIN = "3d3eb5e12bd5dba88dfbc5b288b3bcd0f2fa3cc5c00f8dd8933dda54ba80d9c5"
ORIGINAL = "03ac3b12d8f45727885db6cab5c079eec4964b4d"


def table():
    raw = TABLE.read_bytes()
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("Review changed symbol dictionary")
    data = json.loads(raw)
    for key, entry in data.items():
        if key != "@C:" + entry["sha256"][:12]:
            raise ValueError("Mismatched short symbol")
    return data


def normalized(data):
    # Match the resolver's UTF-8 read_text() followed by encode().
    return data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


def resolve_original(symbol):
    """Resolve only an explicit symbol in the pinned historical snapshot."""
    entry = table()[symbol]
    raw = subprocess.check_output(["git", "show", ORIGINAL + ":" + entry["path"]], cwd=ROOT)
    content = normalized(raw)
    if sha256(content).hexdigest() != entry["sha256"]:
        raise ValueError(f"Different historical content for {symbol}")
    return content.decode("utf-8")


def audit():
    files = subprocess.check_output(["git", "ls-files", "-z", "--", "LAW/CANON/*.md"], cwd=ROOT)
    current, matches = {}, defaultdict(list)
    for name in files.decode().split("\0")[:-1]:
        path = ROOT / name
        if not path.is_file() or path.resolve() != path:
            continue
        digest = sha256(normalized(path.read_bytes())).hexdigest()
        current[name] = digest
        matches[digest].append(name)
    for symbol, entry in table().items():
        resolve_original(symbol)
        name, digest = entry["path"], entry["sha256"]
        status = "missing" if name not in current else "exact" if current[name] == digest else "changed"
        yield dict(symbol=symbol, recorded=name, status=status, exact_paths=matches[digest])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true")
    rows = list(audit())
    if parser.parse_args().details:
        print(json.dumps(rows, indent=2))
    print(f"{len(rows)} historical documents verified at {ORIGINAL[:8]}")
    print("At recorded paths", dict(Counter(r["status"] for r in rows)))
    print("Exact content anywhere in tracked LAW/CANON Markdown",
          sum(bool(r["exact_paths"]) for r in rows))
