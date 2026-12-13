"""Verify the post hoc joint-optimality corollary and its exact hypotheses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B corollary.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from fractions import Fraction as F

from base41 import BANDS, HERE, check, finish, options, pins, require
from verify import kernel, witness


def replay(write):
    frozen = pins("corollary.py", "Placement.lean", "Joint.lean", "fits.json", "verify.py",
                  "audit.json", "evidence_upper.json", "evidence_lower.json")
    base = (HERE/"Placement.lean").read_text()
    text = (HERE/"Joint.lean").read_text()
    # Use one kernel context without relying on precompiled local modules.
    require(text.count("import Placement") == 1, "Unexpected module dependency")
    result = kernel(text.replace("import Placement", base))
    report = result.compiler_output.splitlines()
    require(len(report) == 5 and report[-1].startswith("'Placement.simultaneous' depends on axioms:")
            and all(s.endswith("[propext, Classical.choice, Quot.sound]") for s in report),
            result.compiler_output)
    panels = check("fits.json")["panels"]
    audit = check("audit.json")["panels"]
    counts = {}
    for key in BANDS:
        count = 0
        for row in panels[key]:
            sites = row["sites"]
            chosen = row["estimates"]["primary"]
            r, z = witness(sites, chosen)
            selected = [list(map(lambda n: F(str(n)), sites[i][1:4])) for i in chosen["sites"]]
            (u, c), (v, d) = sorted((a/b, h/abs(b)) for a, b, h in selected)
            require(0 <= u < v and r*(v-u) == c+d and -z == c+u*r == (v*c+u*d)/(v-u),
                    "The corollary does not apply")
            require(abs(float(-z)-chosen["radii"][1]) <= 1e-10*float(-z), "Rz mismatch")
            count += 1
        require(count == audit[key]["same_x_z_joint"], "Independent count")
        counts[key] = count
    print(sum(counts.values()), "simultaneous optima verified")
    finish("corollary.json", frozen, write, counts=counts, status=result.status,
           certificate=result.certificate_sha256, lock=result.lock_sha256, dependencies=report)


if __name__ == "__main__":
    replay(options(__doc__).write)
