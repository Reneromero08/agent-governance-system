"""Bind the observed incidence tables to Lean and enumerate all length codes up to relabeling.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh advice210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from hashlib import sha256
from itertools import product
from pathlib import Path

from band210 import check, finish, options, pins, require
from ambiguity210 import common
from game210 import K
from theory194 import proof
from verify188 import kernel

LAWS = ("split", "refine", "uncertainty", "obstruction", "criterion")
NAMES = ("real1", "real2", "t1", "t5", "t20", "t50", "t100")
SRC = ("advice210.py", "ProbeAdvice.lean", "ambiguity210.py", "game210.py", "verify188.py",
       "theory194.py", "ambiguity.json", "support.json", "cover.json")


def codes():
    # Restricted growth strings uniquely label the 15 partitions of four objects.
    return [c for c in product(K, repeat=4) if c[0] == 0 and
            all(c[k] <= max(c[:k])+1 for k in K[1:])]


def study(matrix, padded):
    output = []
    for c in codes():
        choices = [common(matrix, [k for k in K if c[k] == v]) for v in range(max(c)+1)]
        works = all(choices)
        require(works == (c[1] != c[3] or (not padded and c[2] != c[3])), "Partition law failed")
        output.append(dict(code=c, choices=choices, works=works))
    require(len(output) == 15, "Incomplete partition scan")
    return output


def bind(measured):
    # Keep the exact theorem definitions. Test every positive and negative cell.
    raw = Path(__file__).with_name("ProbeAdvice.lean").read_text(encoding="utf-8")
    source = [raw.split("#print axioms")[0], "namespace ProbeAdvice", "open Site Size"]
    names = []
    for mode in ("raw", "padded"):
        p = "true" if mode == "padded" else "false"
        for j, site in enumerate(NAMES):
            for k, n in enumerate(measured["lengths"]):
                tag = f"cell_{mode}_{j}_{k}"
                names.append(tag)
                expected = "" if measured[mode]["matrix"][j][k] else "\u00ac "
                source += [f"theorem {tag} : {expected}(rule {p} () {site} n{n}) := by",
                           "-- BEGIN_PROOF:"+tag, "  simp [rule]", "-- END_PROOF:"+tag]
    source.append("end ProbeAdvice")
    source.extend("#print axioms ProbeAdvice."+tag for tag in names)
    body = "\n".join(source)+"\n"
    cert = kernel(body)
    lines = cert.compiler_output.splitlines()
    require(len(lines) == len(names) == 56, "Incomplete cell bindings")
    for tag, line in zip(names, lines, strict=True):
        prefix = "'ProbeAdvice."+tag+"' "
        require(line in (prefix+"does not depend on any axioms", prefix+"depends on axioms: [propext]",
                         prefix+"depends on axioms: [propext, Classical.choice, Quot.sound]"), line)
    return dict(sha256=cert.certificate_sha256, lock=cert.lock_sha256, exact_source=sha256(body.encode()).hexdigest(),
                status=cert.status, cells=len(lines), dependencies=sorted(set(t.split("' ")[1] for t in lines)))


def run(write):
    src = pins(*SRC)
    data = check("ambiguity.json")
    require(data["lengths"] == [11,25,27,28] and data["sites"] == [[7,0],[9,0],[5,1],[5,5],[5,20],[5,50],[5,100]],
            "Input convention")
    rows = {k: study(data[k]["matrix"], k == "padded") for k in ("raw","padded")}
    require(data["raw"]["minimal"] == [[25,27,28]] and data["padded"]["minimal"] == [[25,28]],
            "Blocker drift")
    laws, bindings = proof("ProbeAdvice", LAWS), bind(data)
    print("Theorems", len(laws["dependencies"]), "checked cells", bindings["cells"],
          "partitions passing", {k: sum(t["works"] for t in v) for k, v in rows.items()})
    finish("advice.json", src, write, laws=laws, bindings=bindings, partitions=rows,
           scope="Logical consequences of the measured incidence tables for state 26. "
           "Inputs are numerical enclosures. Message cost is separate from the chosen observation.")


if __name__ == "__main__":
    run(options(__doc__).write)
