"""Bind the archived reply masks to Lean and verify dependencies and statement locks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
"""
import ast
import re
import subprocess
import sys

from source import HOME, LAB, TWINS, check, digest, encode, library, projections, seal, source_hashes

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import audit_lean_certificate, extract_locked_skeleton, find_lean_binary

NAMES = {
    "Packets": "noise partial_law all_three adaptive equal_independent same_seed flip_last",
    "Local": "population shared exceptional translated first_hit sizes two_directions broken",
    "Cover": ("join prepend walk necessary determined shift same_class nonempty point_eq connected "
              "valid sufficient criterion triangle"),
}


def bindings():
    source = (HOME/"Packets.lean").read_text()
    masks = library()
    for key, key2, profiles in (("even", "eBC", TWINS[0]), ("odd", "oBC", TWINS[1])):
        matched = re.search(rf"def {key} : List Nat := (\[.*\])", source)
        pairs = re.search(rf"def {key2} : List \(Nat \u00d7 Nat\) := (\[.*\])", source)
        check(matched and ast.literal_eval(matched[1]) == list(profiles), "Changed profiles")
        check(pairs and ast.literal_eval(pairs[1]) == [tuple(masks[x][1][1:]) for x in profiles],
              "Changed loss masks")
    axes = re.search(r"def axes : List Nat := (\[.*\])", (HOME/"Local.lean").read_text())
    check(axes and ast.literal_eval(axes[1]) == list(projections()[0]), "Different axes")


def dependencies(name, lines):
    result = {}
    for line in lines:
        m = re.fullmatch(r"'(\w+)\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(m and m[1] == name and m[2] not in result, "Unexpected Lean output "+line)
        deps = m[3].split(", ") if m[3] else []
        check(set(deps) <= {"propext", "Quot.sound", "Classical.choice"}, "Unexpected axiom")
        result[m[2]] = deps
    check(list(result) == NAMES[name].split(), "Wrong statement list")
    return result


def verify(write=False):
    bindings()
    lean = find_lean_binary()
    check(lean, "Lean 4.35.0 required")
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    check("version 4.35.0," in version, "Different Lean compiler")
    files = {}
    for name in NAMES:
        path = HOME/(name+".lean")
        source = path.read_text()
        errors = audit_lean_certificate(source)
        check(not errors, str(errors))
        _, lock = extract_locked_skeleton(source)
        out = subprocess.run([lean, str(path)], text=True, capture_output=True, timeout=150)
        check(out.returncode == 0 and not out.stderr, out.stderr+out.stdout)
        check(source.encode() == path.read_bytes(), "Changed while checking")
        files[name] = dict(lock=lock, dependencies=dependencies(name, out.stdout.splitlines()))
    names = ["verified.json", "proofs.py", *(n+".lean" for n in NAMES)]
    receipt = dict(hashes=source_hashes(HOME, names), files=files, version=version,
                   auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
                   method="FormalGen static source audit and lock extraction, direct Lean kernel")
    seal("proofs.json", encode(receipt), write)
    print("Checked", sum(len(x["dependencies"]) for x in files.values()), "Lean statements", digest("proofs.json"))
