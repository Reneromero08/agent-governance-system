"""Quick independent check of all 21 minimal contradictions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B check_planes.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, verify the compact obstruction catalog
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-shift parity certificates
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

# Permit both direct script execution and python -m d4_audit.<module>.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = Path(__file__).resolve().parent.name

from . import basis, census, plane_test, run

require = census.require
ref = census.ref

N = 1 << 14


def valid(proof, a):
    """Check only raw equation selection and the original five shift matrices."""
    if len(proof) != 16*N or set(proof) != {0, 1} or sum(proof[15*N:]) % 2 != 1:
        return False
    selected = [divmod(i, N) for i, v in enumerate(proof) if v]
    for c in [[0]*4] + a:
        shifts = [0]
        for v in c:
            shifts += [s ^ v for s in shifts]
        odd = bytearray(N)
        for x, r in selected:
            odd[r ^ shifts[x]] ^= 1
        if any(odd):
            return False
    return True


def check(root):
    run.build(root, "lift")
    run.build(root, "graded")
    digest = hashlib.sha256()
    sizes = []
    lines = []
    for u, v in plane_test.PLANES:
        a = ref.tuple_from_kernel([u, v], 14)
        require(ref.i5_free_tuple(a, s=14), "local failure in minimal catalog")
        require(ref.homog_check_unsat(a, 4, 14)[0], "D4 accepted excluded plane")
        require(len(set(plane_test.obstruction(a)) & {u, v, u ^ v}) == 2, "plane not recovered")
        inp = " ".join(map(str, [14]+sum(a, []))) + "\n"
        proof = bytearray(subprocess.check_output([root / "lift", "raw"], input=inp.encode()))
        require(valid(proof, a), "invalid raw parity")
        digest.update(proof)
        sizes.append(sum(proof))
        for i in (0, 15*N):
            proof[i] ^= 1
            require(not valid(proof, a), "corruption accepted")
            proof[i] ^= 1
        lines.extend(ref.tuple_from_kernel([w], 15) for w in (u, v, u ^ v))
    require(run.sequence(root, "graded", 15, lines) == [2]*63, "nonminimal plane")
    old = census.reference()
    for name in ("A11", "s11_053", "PURE_I6", "B4_STAR", "W4_11"):
        a = old[name]
        witness = plane_test.obstruction(a)
        print(name, witness)
        require((witness is None) == (name in ("B4_STAR", "W4_11")), "control")
        if witness:
            require(len(witness) == 2 and len(set(witness)) == 2, "not a plane")
        require(plane_test.obstruction(basis.change(a, (3,0,0))) == witness, "basis changed kernel")
        # Embed the image in a larger register, permute slots, re-center,
        # then use an input GL(4) that moves the all-ones target.
        shifts = [[0]*4] + a
        gl = (3, 2, 4, 8)
        b = [[ref.apply_cols(t, x) ^ ref.apply_cols(shifts[3], x) for x in gl]
             for t in (shifts[2], shifts[0], shifts[4], shifts[1])]
        padded = [[v | ((v & 1) << 27) for v in c] for c in b]
        require((plane_test.obstruction(padded) is None) == (witness is None), "transfer mismatch")
    require(plane_test.obstruction([[0]*4]*4) == (1,), "zero map")
    require(plane_test.obstruction([[1 << (4*j+i) for i in range(4)] for j in range(4)]) is None,
            "injective map")
    return dict(planes=len(sizes), proper_lines=len(lines), corruptions=2*len(sizes),
                raw_sizes=sizes, raw_sha256=digest.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scratch", type=Path, default=os.environ.get("AGS_LAB_SCRATCH"))
    args = parser.parse_args()
    out = check(run.make_root(args.scratch))
    print(json.dumps(out, sort_keys=True, indent=2))
    require(out == json.loads((census.HOME/"results.json").read_bytes())["quick"], "receipt changed")
