"""Read the frozen parent without modifying its evidence or importing its score.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"discovery"
sys.path.insert(0, str(PARENT))
from common import WIDTH, archive, check, decode, digest, filehash, ident, mode, pack
from views import BUDGET, SLOTS, bits

PARENT_PIN = "f8610c356d75632e0ac86d79438f580601c75168c72222e227e3ec4853ce71b9"
SURVEYS = "cc5768299835b01488de344f327dc699dd4b09eacdff79e6ab7022d63f9a3f5c"
PREDICTIONS = "4cf844c520833e2e06b618e8b66536cba42324292b3ce711789cb9d007e93068"


def pins(*names):
    return {n: filehash(HERE/n) for n in names}


def retain(name, value, write):
    data = value if isinstance(value, bytes) else pack(value)+b"\n"
    path = HERE/name
    if write and not path.exists():
        with path.open("xb") as out:
            out.write(data)
    check(path.read_bytes() == data, "Replay drift in "+name)
    return digest(data)


def worker(name, payload):
    p = subprocess.run([sys.executable, "-B", "-s", name, "worker"], cwd=HERE, timeout=600,
                       input=pack(payload), capture_output=True)
    check(p.returncode == 0, p.stderr.decode()[-1800:])
    return decode(p.stdout)


def validate(obs):
    check(type(obs) is dict and set(obs) == {"lines", "response"} and
          type(obs["lines"]) is int and 4 <= obs["lines"] <= 12 and
          type(obs["response"]) is list and 0 < len(obs["response"]) <= SLOTS and
          all(type(r) is int and 0 < r < (1 << obs["lines"]) for r in obs["response"]),
          "Use only 4 to 12 lines and 1 to 16 nonzero binary response masks")
    return obs["response"]


def development():
    from geometry import import_memory
    archive()
    eps = import_memory((PARENT/"learned.holo").read_bytes(), SURVEYS)
    views = [{k: ep["survey"][k] for k in ("lines", "response")} for ep in eps]
    check(len(views) == 120 and all(validate(v) for v in views), "Missing survey")
    return views


def restrict_reads(files):
    # Reproducibility guard against accidental inputs, not a security sandbox.
    def guard(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0])
        if path.suffix in (".holo", ".json", ".npz", ".pt") or path.name in files:
            if path.resolve().is_relative_to(HERE.parents[2]):
                raise PermissionError("Offline data disabled")
    sys.addaudithook(guard)
    try:
        (PARENT/"learned.holo").read_bytes()
    except PermissionError:
        return
    raise ValueError("Isolation missing")
