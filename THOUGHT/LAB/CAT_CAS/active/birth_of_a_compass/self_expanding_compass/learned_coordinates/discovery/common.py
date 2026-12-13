"""Bind public observations, frozen inputs and catalytic packets to their producers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from pathlib import Path
import subprocess
import sys

HOME = Path(__file__).resolve().parent
OLD = HOME.parent/"diagnosis"
sys.path.insert(0, str(OLD))
from shared import HERE, ROOT, archive, check, decode, digest, filehash, mode, pack
from ledger import LAB, WIDTH, ident, residual, span


def pins(*names):
    return {name: filehash(HOME/name) for name in names}


def keep(name, data, write):
    raw = data if isinstance(data, bytes) else pack(data)+b"\n"
    path = HOME/name
    if write and not path.exists():
        with path.open("xb") as handle:
            handle.write(raw)
    check(path.read_bytes() == raw, "Changed replay "+name)
    return digest(raw)


def read(name, expected):
    raw = (HOME/name).read_bytes()
    check(digest(raw) == expected, "Changed input "+name)
    record = decode(raw)
    if "hashes" in record:
        check(pins(*record["hashes"]) == record["hashes"], "Changed source for "+name)
    return record


def worker(script, payload):
    job = subprocess.run([sys.executable, "-B", "-s", script, "worker"], cwd=HOME,
                         input=pack(payload), capture_output=True, timeout=600)
    check(job.returncode == 0, job.stderr.decode()[-1600:])
    return decode(job.stdout)
