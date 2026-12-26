"""The public challenge generator and the coarse-calibration boundary."""
from hashlib import sha256
from pathlib import Path
import json
import random

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMPASS = ROOT / "CAT_CAS/active/birth_of_a_compass"
DICT = COMPASS / "knowability_engine/universal/dictionary.json"
PIN = "d7af8aefeec86cd8b086d10cc8c003d9cdaa0e18b6b9f4ea3976fadab87042cc"
PANELS = ("resident24", "compass384", "gas101", "cycle101")
SCALE = 2**68


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def wire(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def key(b):
    return sha256(b).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def save(path, obj, compact=False):
    with path.open("xb") as f:
        f.write((wire(obj) if compact else json.dumps(obj, indent=2, sort_keys=True).encode())+b"\n")


def generate(seed, panel):
    rng = random.Random(key(wire([seed, panel])))
    jobs = []
    for i in range(32):
        if panel == "resident24":
            if i % 8 == 0:
                order = rng.sample(range(24), 24)
            row = dict(layout=order, keep=sorted(rng.sample(range(24), 12)),
                       request=sorted(rng.sample(range(18), rng.randrange(3, 7))))
        elif panel == "compass384":
            row = dict(routes=rng.sample(range(384), 1+i%2),
                       state=rng.randrange(16), pair=rng.randrange(6))
        else:
            row = dict(axes=rng.sample(range(3), 1+i%2), weights=rng.choices(range(1, 101), k=21),
                       noise_den=rng.choice([2, 8, 64, 512]), precision=0 if i%8 == 7 else 10)
        jobs.append(row)
    require(len(set(map(wire, jobs))) == 32, "duplicate challenge")
    return jobs


def public(panel, jobs):
    """Only this acquisition step reads the saved calibration before prediction."""
    if panel in ("resident24", "compass384"):
        return dict(jobs=jobs), 0
    raw = DICT.read_bytes()
    require(key(raw) == PIN, "E17 dictionary drift")
    table = json.loads(raw)[panel[:-3]]
    # Each job is given its own bounded instrument. The service uses that
    # calibration alone, including on the deliberately coarse questions.
    packet = []
    for job in jobs:
        unit = SCALE >> job["precision"]
        rows = [[[((v + unit//2)//unit)*unit for v in atom] for atom in table[a]]
                for a in job["axes"]]
        packet.append(dict(**job, centers=rows))
    return dict(jobs=packet), len(raw)
