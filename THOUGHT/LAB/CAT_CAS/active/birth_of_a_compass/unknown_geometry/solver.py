"""Run the solver on measured shapes and check its lower-bound certificates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile

from rejections import certify, demand


HERE = Path(__file__).resolve().parent


def synthesize(shapes):
    """Use the launcher's managed disk-backed TMPDIR for compiler outputs."""
    seq = sorted(set(shapes))
    scratch = Path(os.environ["TMPDIR"]).resolve(strict=True)
    kind = subprocess.check_output(["findmnt", "-no", "FSTYPE", "-T", str(scratch)], text=True)
    demand(kind.strip() not in ("tmpfs", "ramfs"), "Disk-backed Scratch required")
    binary = Path(tempfile.mkdtemp(prefix="panel-solver-", dir=scratch))/"policies"
    subprocess.run(["rustc", "--edition=2021", "-O", str(HERE/"policies.rs"),
                    "-o", str(binary)], check=True)
    return run(binary, seq)


def run(binary, seq):
    data = subprocess.check_output([str(binary)], input=("\n".join(seq)+"\n").encode())
    rows, plans = set(), {}
    for line in data.splitlines():
        if line.startswith(b"!"):
            _, d, record = line.split()
            rows.add((int(d), record))
        else:
            d, raw, words = line.split(b" ", 2)
            shape = raw.decode()
            demand(shape not in plans, "Duplicate solution")
            plans[shape] = int(d), tuple(map(int, words.split()))
    demand(list(plans) == seq, "Missing or misaligned output")
    failures = certify(rows, {s: h for s, (h, _) in plans.items()})
    return plans, dict(sha256=sha256(data).hexdigest(), checks=failures)
