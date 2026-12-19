"""Build a checked input manifest. Import only the pinned parent experiment.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, local kernel orbits and unrestricted table checks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary five-shift calibration
"""
import hashlib
import json
import subprocess
import sys
from types import ModuleType
from pathlib import Path

HOME = Path(__file__).resolve().parent
PARENT = HOME.parent
REVISION = "c154d1de3930d4c83da50f188d5cbfc71f9beeb6"
CENSUS = "ae92563a75fb85bd240ad2aed8746f7bc24acb8d207fb8b5fba71b084beccba1"
PINS = {
    "i6_gluing_strike.py": "2278baee24456f49f445d78d8e2073ebdedc2109cae1c4d32ed87ed06c655f37",
    "i6_gluing_results.json": "27a080e361d73cebaac1a29433804d4c50e05be1f56a4f0bf660c7ff73adf5ba",
    "i6_exact_solver.c": "401a42ba3f026b3217aea48b0524d1b2e0749b1215cf6037b4b4f7d155f6fc22",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(name):
    """Keep the published baseline reproducible after upstream rank corrections."""
    path = PARENT / name
    raw = path.read_bytes() if path.is_file() else b""
    if sha(raw) != PINS[name] and name in ("i6_gluing_strike.py", "i6_gluing_results.json"):
        raw = subprocess.check_output(["git", "show", f"{REVISION}:./{name}"], cwd=PARENT)
        print(f"Reading {name} from pinned Git revision {REVISION}", file=sys.stderr)
    require(sha(raw) == PINS[name], f"reference changed: {name}")
    return raw


# The compiler still reads the live C file. Only the hash-verified Python
# and JSON bytes are read in memory from Git when the live files differ.
pinned("i6_exact_solver.c")
ref = ModuleType("i6")
ref.__file__ = str(PARENT / "i6_gluing_strike.py")
exec(compile(pinned("i6_gluing_strike.py"), ref.__file__, "exec"), ref.__dict__)
REFERENCE_JSON = pinned("i6_gluing_results.json")


def reference():
    data = json.loads(REFERENCE_JSON)
    samples = {t["id"]: t["A"] for t in data["census"]["tuples"] if t["s"] == 11}
    samples.update({k: v["columns"] for k, v in data["anchors"].items() if v.get("s") == 11})
    return samples


def spaces(root):
    raw = (root / "orbits.txt").read_bytes()
    require(sha(raw) == CENSUS, "kernel manifest mismatch")
    for line in raw.splitlines():
        d, mass, *basis = map(int, line.split())
        require(len(basis) == d, "bad census row")
        yield d, mass, tuple(basis)


def identify(root, bases):
    inp = "".join(f"{len(b)} " + " ".join(map(str, b)) + "\n" for b in bases)
    proc = subprocess.run([root / "orbits", "identify"], input=inp, text=True,
                          capture_output=True, check=True)
    out = [tuple(map(int, row.split())) for row in proc.stdout.splitlines()]
    require(len(out) == len(bases), "identification count")
    return out


def cases(root):
    old = reference()
    targets = identify(root, [ref.kernel_basis_from_tuple(a) for a in old.values()])
    match = set(targets)
    for d, mass, b in spaces(root):
        if d != 5:
            continue
        a = ref.tuple_from_kernel(b, 11)
        require(ref.i5_free_tuple(a), "inadmissible representative")
        for w in b:
            v = 0
            for j, cols in enumerate(a):
                v ^= ref.apply_cols(cols, (w >> (4*j)) & 15)
            require(v == 0, "bad quotient map")
        match.discard(b)
        yield mass, b, a, [k for k, t in zip(old, targets) if t == b]
    require(not match, "original classes missing")


def check_parity(a, points, radius=11):
    # Restore x=0 rows to turn the reduced proof into a five-table proof.
    require(points and len(points) == len(set(points)), "bad proof cardinality")
    starts = set()
    for x, r in points:
        require(0 < x < 16 and 0 <= r < 2048 and r.bit_count() <= radius, "bad point")
        starts.symmetric_difference_update((r,))
    require(sum(x == 15 for x, r in points) % 2 == 1, "target parity")
    for cols in [[0]*4] + a:
        shifts = [0]
        for c in cols:
            shifts += [u ^ c for u in shifts]
        odd = set(starts)
        for x, r in points:
            odd.symmetric_difference_update((r ^ shifts[x],))
        require(not odd, "address parity")
    return len(points) + len(starts)


def unrestricted(job):
    root, a = job
    got = ref.run_c_solver(root / "exact", "full", 11, a, proof=True, sol=True)
    if got["sat"]:
        require(got["verified"] and ref.verify_sat_tables(a, 11, got["tables"]) == 0,
                "table replay failed")
        return True, 32768, sha(bytes.fromhex("".join(got["tables"])))
    points = got["proof_points"]
    size = check_parity(a, points)
    return False, size, sha(b"".join((2048*x+r).to_bytes(2, "little") for x, r in points))
