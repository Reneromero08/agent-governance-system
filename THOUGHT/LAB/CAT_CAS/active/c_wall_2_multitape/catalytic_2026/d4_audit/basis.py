"""Fixed coordinate tests and a separate sweep on the published miss.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, dependence of restricted contradictions on coordinates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite masks of the register
"""
from . import census

require = census.require

BASES = ((0, 0, 0), (3, 0, 0), (173, 86, 213))


def change(a, masks):
    def shear(v):
        for bit, m in enumerate(masks, 8):
            if (v >> bit) & 1:
                v ^= m
        return v

    require(len(masks) == 3 and all(0 <= m < 256 for m in masks), "bad shear")
    b = [[shear(v) for v in cols] for cols in a]
    require(b[:2] == a[:2] and [[shear(v) for v in c] for c in b] == a, "not involutive")
    return b


def restricted(root, a, radius):
    got = census.ref.run_c_solver(root / "exact", "ball", 11, a, R=radius, proof=True)
    if got["sat"]:
        require(got["verified"], "unverified solution")
        return False
    census.check_parity(a, got["proof_points"], radius)
    return True


def first_hit(job):
    root, a, masks, probe_five = job
    b = change(a, masks)
    if restricted(root, b, 3):
        return 3  # also detected at four, possibly detected even earlier
    if restricted(root, b, 4):
        return 4
    if probe_five and restricted(root, b, 5):
        return 5
    return 0


def sweep_jobs(root):
    anchor = census.reference()["s11_053"]
    yield root, anchor, BASES[0], True
    for i in range(3):
        for mask in range(1, 256):
            masks = tuple(mask if k == i else 0 for k in range(3))
            yield root, anchor, masks, masks == BASES[1]


def paired_jobs(root, rows):
    for _, _, a, _ in rows:
        for masks in BASES:
            yield root, a, masks, False
