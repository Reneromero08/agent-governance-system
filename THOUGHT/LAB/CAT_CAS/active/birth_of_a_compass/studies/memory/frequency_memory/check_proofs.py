"""Match each Lean input to the records and audit the kernel's dependencies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube
"""
import ast
import re
import subprocess
import sys

from history import HOME, LAB, check, digest, read, seal, source_hashes
from protection import LOCK

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import audit_lean_certificate, extract_locked_skeleton, find_lean_binary

PINS = {
    **LOCK,
    "counters.json": "081d2e8fc8b7d1649513326cbc088613988a7cbdb9d824effcb4d83698e75460",
    "witness.json": "404de4137813abf7c1d99974c1687007d78f8e4bf4db03c5872c43e8faf014e5",
    "protected.json": "2ff101503775fe8721faf67edcc94d4d69199feda0514a6ab867c5859dc632ed",
    "Frequency.lean": "687f52f737babff3e2b8e27dc50a5fde7eabeea2dc4ce3c121dc90eb9e1dde5a"
}

THEOREMS = ("incidence sufficient support greedy bound reversal commonAction bonuses "
            "ceiling otherReversal everyPopulation gap").split()


def bind(source):
    first = read("frequency.json")
    second = read("counters.json")["witness"]["cases"]
    protected = read("protected.json")
    cases = first["witness"]["cases"]
    rows = {"balanced": cases["buy"], "skewed": cases["wait"],
            "smallFamily": second["wait"], "largeFamily": second["buy"]}
    for name, row in rows.items():
        expected = f"def {name} : Nat \u00d7 Nat := ({row['take']}, {row['keep']})"
        check(expected in source, "Wrong witness "+name)
    for name, data in [("resetCounts", first["policies"]["selective"]),
                       ("protectedCounts", protected["chosen"]["by_world"])]:
        match = re.search(r"def "+name+r" : List Nat :=\s*(\[[^\]]+\])", source)
        check(match and ast.literal_eval(match[1]) == data, "Different scores")
    for key, n in [("optimum", protected["chosen"]["weighted_optimum"]),
                   ("minimumBonus", protected["floor_bonus"])]:
        check(f"def {key} : Nat := {n}" in source, "Different bound")


def run(write=False):
    check(source_hashes(HOME, PINS) == PINS, "Different source")
    path = HOME/"Frequency.lean"
    source = path.read_text(encoding="utf-8")
    bind(source)
    errors = audit_lean_certificate(source)
    check(not errors, str(errors))
    _, lock = extract_locked_skeleton(source)
    lean = find_lean_binary()
    check(lean, "Lean 4.35.0 is required")
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    check("version 4.35.0," in version, "Different compiler")
    out = subprocess.run([lean, str(path)], text=True, capture_output=True, timeout=120)
    check(out.returncode == 0 and not out.stderr, out.stderr+out.stdout)
    check(path.read_bytes() == source.encode(), "Source changed")
    deps = {}
    for line in out.stdout.splitlines():
        m = re.fullmatch(r"'Frequency\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(m and m[1] not in deps, "Unexpected Lean output "+line)
        deps[m[1]] = m[2].split(", ") if m[2] else []
        check(set(deps[m[1]]) <= {"propext", "Quot.sound"}, "Unexpected axiom")
    check(list(deps) == THEOREMS, "Missing theorem")
    hashes = source_hashes(HOME, [*PINS, "check_proofs.py"])
    rec = dict(hashes=hashes, version=version, lock=lock, dependencies=deps,
               method="FormalGen static audit and lock extraction, direct Lean kernel",
               auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"))
    seal("proofs.json", rec, write)
    print("Lean statements", len(THEOREMS), digest("proofs.json"), flush=True)
