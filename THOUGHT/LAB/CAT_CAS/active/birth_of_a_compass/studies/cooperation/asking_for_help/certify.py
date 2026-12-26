"""Check statement locks, every Lean dependency and the finite panel projections.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels
"""
import json
import re
import subprocess
import sys

from panels import HOME, LAB, check, digest, encode, read, seal, source_hashes
from worlds import FIRST

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import audit_lean_certificate, extract_locked_skeleton, find_lean_binary

NAMES = {
    "Advice": "totals doubled price lost_to_noise buy blind same_winner covers",
    "Families": ("together_eval overlap_eval exclusive_eval identical all_equal bit_suffices third_action "
                 "local_agreement no_common every_bit balanced_eval pair_laws third_price"),
    "Edges": "adjacent feasible base slice unique only_two distinct one_bit",
}


def bindings():
    report = read("worlds.json")["families"]
    other = read("generated.json")["recorded"]
    expected = {"first": list(FIRST)}
    for case, name in zip(("together", "overlap", "exclusive"), ("same", "pairs", "single"), strict=True):
        expected[case] = report[case]["middle"]
        expected[name] = report[case]["values"]
    for i, name in enumerate(("even", "odd")):
        expected[name+"Cols"] = other["columns"][i]
        expected[name+"Rows"] = other["tables"][i]
    code = (HOME/"Families.lean").read_text()
    found = {key: json.loads(values) for key, values in re.findall(
        r"def (\w+) : (?:List Nat|Matrix) := (\[[0-9,\[\]]+\])", code)}
    check(found == expected, "Different Lean world")
    scene = (HOME/"two-cubes.html").read_text()
    tables = re.search(r"const tables = (\[.*\]);", scene)
    check(tables and json.loads(tables[1]) == other["tables"], "Different visual values")


def dependencies(name, lines):
    out = {}
    for line in lines:
        row = re.fullmatch(r"'(\w+)\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(row and row[1] == name and row[2] not in out, "Bad proof record "+line)
        deps = [] if not row[3] else row[3].split(", ")
        check(set(deps) <= {"propext", "Quot.sound", "Classical.choice"}, "Unexpected dependency")
        out[row[2]] = deps
    check(list(out) == NAMES[name].split(), "Missing theorem")
    return out


def verify(write=False):
    bindings()
    compiler = find_lean_binary()
    check(compiler, "Lean 4.35.0 required")
    version = subprocess.check_output([compiler, "--version"], text=True).strip()
    check("version 4.35.0," in version, "Different compiler")
    files = {}
    for name in NAMES:
        path = HOME/(name+".lean")
        code = path.read_text()
        errors = audit_lean_certificate(code)
        check(not errors, str(errors))
        _, lock = extract_locked_skeleton(code)
        result = subprocess.run([compiler, str(path)], capture_output=True, text=True, timeout=120)
        check(result.returncode == 0 and not result.stderr, result.stdout+result.stderr)
        check(code.encode() == path.read_bytes(), "Changed during proof")
        files[name] = dict(lock=lock, dependencies=dependencies(name, result.stdout.splitlines()))
    names = ["audit.json", "generated.json", "certify.py", "two-cubes.html", *(k+".lean" for k in NAMES)]
    record = dict(hashes=source_hashes(HOME, names), files=files, version=version,
                  auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
                  method="FormalGen static source audit and lock extraction, direct Lean kernel")
    seal("proofs.json", encode(record), write)
    print("Lean checked", sum(len(x["dependencies"]) for x in files.values()), digest("proofs.json"))
