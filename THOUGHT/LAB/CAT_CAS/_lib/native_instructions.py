"""CatOS and NEO compatibility check for the legacy x86 instruction profile."""
from pathlib import Path
import re
import subprocess


BANNED_INSN_RE = re.compile(
    r"\b(v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)


def count_banned_insns(so_path: Path) -> int:
    out = subprocess.check_output(["objdump", "-d", str(so_path)], text=True)
    banned = 0
    for ln in out.splitlines():
        if "\t" not in ln:
            continue
        parts = ln.split("\t")
        if len(parts) >= 3 and parts[2].strip():
            mnem = parts[2].strip().split()[0]
            if BANNED_INSN_RE.fullmatch(mnem):
                banned += 1
    return banned
