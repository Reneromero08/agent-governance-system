"""Check the arithmetic replay and certify the finite lemmas through FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 verify distinguishability after multiplicity truncation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: arithmetic witness and two fixed lists
"""
import argparse
from hashlib import sha256
from math import gcd, prod
from pathlib import Path
import re
import subprocess
import sys

from radical import HERE, PRIMES, catalogue, encode, evaluate, require

sys.path.insert(0, str(HERE.parents[3]/"FORMALGEN"))
from formalgen import certify_lean_source, find_lean_binary


def verify():
    replay = encode(evaluate())
    require(replay == (HERE/"results.json").read_bytes(), "Data drift")
    code = (HERE/"Radical.lean").read_text(encoding="utf8")
    literals = code.split("def five : List Row :=", 1)[1].split("def four :=", 1)[0]
    panel = [(int(a), int(b), int(a)+int(b)) for a, b in re.findall(r"\((\d+), (\d+)\)", literals)]
    require(panel == catalogue(PRIMES) and [t for t in panel if prod(t) % 11] ==
            catalogue(PRIMES[:4]), "Lean data differ from the computed tables")
    groups = {}
    for row in panel:
        r = tuple(gcd(x, 2310) for x in row)
        key = (r, gcd(prod(row), 2**60))
        groups.setdefault(key, []).append(row)
    repeated = [ts for ts in groups.values() if len(ts) > 1]
    require(repeated == [[(3, 1372, 1375), (27, 28, 55)]] and
            all(len({a % 9 == 0 for a, _, _ in ts}) == len(ts) for ts in repeated),
            "Adaptive repair failed")
    lean = find_lean_binary()
    require(lean is not None, "Lean required")
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    require("version 4.35.0," in version, "Unexpected Lean version")
    cert = certify_lean_source(code, timeout_seconds=120)
    require(cert.passed and cert.status == "lean_kernel_verified",
            (cert.audit_errors, cert.compiler_output[:1200]))
    deps = {}
    for line in cert.compiler_output.splitlines():
        match = re.fullmatch(r"'Radical\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.*)\])", line)
        require(match is not None, line)
        axioms = match[2].split(", ") if match[2] else []
        require(set(axioms) <= {"propext", "Quot.sound", "Classical.choice"}, "Unexpected axiom")
        deps[match[1]] = axioms
    require(set(deps) == {"rows_valid", "four_counts", "five_counts", "twins", "obstruction",
                          "repair_count"}, "Incomplete kernel report")
    return dict(lean=version, status=cert.status, dependencies=deps, code=cert.certificate_sha256,
                lock=cert.lock_sha256, data=sha256(replay).hexdigest(), extra_queries=2,
                verifier=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = verify()
    path = HERE/"verification.json"
    if args.write:
        path.write_bytes(encode(result))
    require(path.read_bytes() == encode(result), "Verification receipt drift")
    print(result)
