"""Lock sources with FormalGen and verify the named statements with Lean.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_checks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 know when a successful action needs a second test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated observers on balanced sign panels
"""
import ast
import re
import subprocess
import sys

from wiring import HOME, LAB, check, digest, encode, read, seal, source_hashes
from evidence import images

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import audit_lean_certificate, extract_locked_skeleton, find_lean_binary

NAMES = {
    "Replay": ("pairFamily threshold twoReadings populations panelRule simulate noCertainUpgrade "
               "rangeForced criterion"),
    "Faces": "binaryHelly oneExtra partition costBound",
}


def bindings():
    source = (HOME/"Replay.lean").read_text()
    pairs = re.search(r"def pairs : List Nat := (\[.*\])", source)
    check(pairs and ast.literal_eval(pairs[1]) == sorted(images(36)), "Changed pair family")
    yes, no = read("geometry.json")["witness"]["records"]
    check([x["losses"][-1][-1] for x in (yes, no)] == [0, 48]
          and yes["paid"][-1][2] == 15, "Different readings")
    check("yes (x : Profile) : List Profile := [1,2,4,x]" in source, "Different singleton code")
    check([s for s in read("certificates.json")["populations"] if {1, 2, 4} <= set(s)] ==
          [sorted([1, 2, 4, z]) for z in (0, 3, 5, 6, 7)], "Different extras")


def dependencies(name, output):
    deps = {}
    for line in output.splitlines():
        m = re.fullmatch(r"'(\w+)\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(m and m[1] == name and m[2] not in deps, "Unexpected Lean output "+line)
        used = m[3].split(", ") if m[3] else []
        check(set(used) <= {"propext", "Classical.choice", "Quot.sound"}, "Unapproved dependency")
        deps[m[2]] = used
    check(list(deps) == NAMES[name].split(), "Missing or reordered statement")
    return deps


def verify(write=False):
    bindings()
    lean = find_lean_binary()
    check(lean, "Lean 4.35.0 required")
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    check("version 4.35.0," in version, "Different Lean version")
    files = {}
    for name in NAMES:
        path = HOME/(name+".lean")
        source = path.read_text()
        errors = audit_lean_certificate(source)
        check(not errors, str(errors))
        _, lock = extract_locked_skeleton(source)
        out = subprocess.run([lean, str(path)], capture_output=True, text=True, timeout=120)
        check(not out.returncode and not out.stderr, out.stderr+out.stdout)
        check(source.encode() == path.read_bytes(), "Source changed")
        files[name] = dict(lock=lock, dependencies=dependencies(name, out.stdout))
    names = ["stability.json", "check_kernel.py", *(n+".lean" for n in NAMES)]
    receipt = dict(hashes=source_hashes(HOME, names), files=files, version=version,
                   auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
                   method="FormalGen static audit and source locks with direct Lean kernel checks")
    seal("proofs.json", encode(receipt), write)
    print("Verified", sum(len(d["dependencies"]) for d in files.values()), "Lean statements", digest("proofs.json"))
