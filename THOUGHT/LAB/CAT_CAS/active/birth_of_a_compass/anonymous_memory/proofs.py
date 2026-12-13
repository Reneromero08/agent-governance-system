"""Apply FormalGen source and lock checks, then run Lean directly on the same files.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
"""
import re
import subprocess
import sys

from tapes import HOME, check_file, digest, encode, require, source_hashes

LAB = HOME.parents[3]
sys.path.insert(0, str(LAB/"FORMALGEN"))
from formalgen import audit_lean_certificate, extract_locked_skeleton, find_lean_binary

EXPECTED = {
    "Transport": ("step clean_run propagate predictive exchange contained obstruction reconstruction "
                  "image_iff exact_decoder factor no_decoder").split(),
    "Bank": ("decode supported_excluded largest recover_state recover_mask left_inverse right_inverse "
             "lower_bound").split(),
}
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}


def dependencies(lines, namespace):
    result = {}
    for line in lines:
        match = re.fullmatch(r"'(\w+)\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        require(match and match[1] == namespace and match[2] not in result, "Invalid Lean report "+line)
        values = match[3].split(", ") if match[3] else []
        require(set(values) <= ALLOWED, "Unapproved proof dependency")
        result[match[2]] = values
    require(list(result) == EXPECTED[namespace], "Missing or unexpected statement")
    return result


def verify(write=False):
    binary = find_lean_binary()
    require(bool(binary), "Lean 4.35.0 required")
    version = subprocess.check_output([binary, "--version"], text=True).strip()
    require("version 4.35.0," in version, "Wrong Lean version")
    files = {}
    for name in EXPECTED:
        path = HOME/(name+".lean")
        source = path.read_text(encoding="utf-8")
        errors = audit_lean_certificate(source)
        require(not errors, str(errors))
        _, lock = extract_locked_skeleton(source)
        out = subprocess.run([binary, str(path)], text=True, capture_output=True, timeout=60, check=True)
        require(not out.stderr and source.encode() == path.read_bytes(), "Compiler warning or source drift")
        deps = dependencies(out.stdout.splitlines(), name)
        files[name] = dict(lock=lock, dependencies=deps, audit_errors=errors)
    hashes = source_hashes(HOME, ["proofs.py", *(n+".lean" for n in EXPECTED), "repair_audit.json"])
    report = dict(hashes=hashes, lean=version, files=files, check="FormalGen static audit and direct Lean",
                  auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"))
    check_file("proofs.json", encode(report), write)
    print("FormalGen audit and Lean checked", sum(map(len, EXPECTED.values())), "statements")
