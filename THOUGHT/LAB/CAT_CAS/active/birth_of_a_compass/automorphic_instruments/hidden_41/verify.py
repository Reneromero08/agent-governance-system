"""Certify the two boundary arguments, check their hypotheses and link receipts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from fractions import Fraction as F
import re
import subprocess
import sys

from base41 import HERE, BANDS, check, options, pins, require
from inputs import encode, hash_bytes

sys.path.insert(0, str(HERE.parents[4] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, certify_lean_source,
                       certify_mechanism_with_evidence, find_lean_binary, generate_chain_reuse_lean)
from formalgen.paired import verify_pair
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("upper", "lower")
FILES = [HERE / f"placement_{s}.mechanism.json" for s in NAMES]
KERNEL = "lean_kernel_verified"


def kernel(code):
    result = certify_lean_source(code, timeout_seconds=180)
    require(result.status == KERNEL and result.passed,
            (result.audit_errors, result.compiler_output[:1500]))
    return result


def proof():
    lean = find_lean_binary()
    require(lean, "A live Lean kernel is required")
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    require("version 4.35.0," in version, "Use the Lab pin, Lean 4.35.0")
    result = kernel((HERE / "Placement.lean").read_text(encoding="utf-8"))
    printed = {}
    for line in result.compiler_output.splitlines():
        m = re.fullmatch(r"'([^']+)' depends on axioms: \[(.*)\]", line)
        plain = re.fullmatch(r"'([^']+)' does not depend on any axioms", line)
        if plain:
            printed[plain[1]] = []
            continue
        require(m, f"Unexpected compiler message: {line}")
        deps = m[2].split(", ")
        require(set(deps) <= {"propext", "Quot.sound", "Classical.choice"}, deps)
        printed[m[1]] = deps
    require(set(printed) == {"Placement."+s for s in ("upper", "twins", "lower", "minimax")},
            "Dependency check missing")
    print(version, "verified", len(printed), "theorem dependencies", flush=True)
    return dict(version=version, dependencies=printed, status=result.status,
                sha256=result.certificate_sha256, lock_sha256=result.lock_sha256)


def bridge(mechanisms):
    first, second = mechanisms
    out = first.object_map()[first.exit_object]
    inp = second.object_map()[second.entry_object]
    types = match_object_interfaces(out, inp)
    exact = check_joint_feasibility(out, inp, types.matched_bindings)
    require(types.all_required_filled and exact.feasible and exact.exact_rational_verified
            and not exact.omitted_nonlinear_constraints, "Unverified boundary")
    chain = assemble_domain_chain_proof(mechanisms)
    require(chain.reused_proof_ids == ("placement_upper:Placement.upper",
                                       "placement_lower:Placement.lower"),
            "Disconnected proof IDs")
    code, _ = generate_chain_reuse_lean(chain)
    cert = kernel(code)
    return dict(chain_sha256=chain.certificate_sha256, kernel=cert.status,
                lean_lock_sha256=cert.lock_sha256, proof_ids=chain.reused_proof_ids,
                witness=chain.transfer_witnesses, exact_rational=exact.exact_rational_verified)


def checks(values, expected):
    return tuple(NumericalTestSpec(key, "Exact replay of " + key,
                                   lambda k=key: values[k], value, rel_tol=0)
                 for key, value in expected.items())


def witness(sites, chosen):
    """Check the Lean premises exactly on decimalized responses, without y."""
    rows = [tuple(F(str(v)) for v in site[1:4]) for site in sites]
    require(all(b != 0 and h > 0 for _, b, h in rows), "Normalization")
    sw = [(a/b, h/abs(b)) for a, b, h in rows]
    (u, c), (v, d) = (sw[k] for k in chosen["sites"])
    require(u != v, "Parallel pair")
    r = (c+d)/abs(v-u)
    require(abs(float(r)-chosen["radii"][0]) <= 1e-10*float(r), "Rx mismatch")
    for a, h in sw:
        for b, g in sw:
            require(r*(b-a) <= h+g, "A better pair exists")
    z = max(-s*r-w for s, w in sw)
    require(all(abs(s*x+y) <= w for s, w in sw
                for x, y in ((r, z), (-r, -z))), "Unattained lower bound")
    return r, z


def replay():
    frozen = pins("verify.py", "fits.json", "Placement.lean", "FREEZE.md", *(p.name for p in FILES))
    panels = check("fits.json")["panels"]
    count, systems, inequalities, twins = 0, 0, 0, 0
    examples = {}
    for band in BANDS:
        examples[band] = []
        for f in panels[band]:
            sites = f["sites"]
            require(len(sites) == 17, "Wrong instrument")
            count += 1
            r, z = witness(sites, f["estimates"]["primary"])
            examples[band].append([str(r), str(z)])
            systems += 1
            inequalities += len(sites)**2
            twins += 2
    require(frozen == pins(*frozen), "Replay changed sources")
    return (dict(systems=count, sites=17), dict(designs=systems, inequalities=inequalities),
            dict(sharp=systems, witnesses=twins), frozen, hash_bytes(encode(examples)))


def seal(data, mechanisms, direct, connection):
    start, middle, end, frozen, solutions = data
    for m, a, b in zip(mechanisms, (start, middle), (middle, end), strict=True):
        require(dict(m.object_map()[m.entry_object].witness) == a and
                dict(m.object_map()[m.exit_object].witness) == b, "Interface mismatch")
    base = certify_mechanism_with_evidence(
        FILES[0], dict(proof=direct, sources=frozen),
        numerical_tests=checks({**start, **middle},
                               dict(systems=523, sites=17, designs=523, inequalities=151147)))
    second = certify_mechanism_with_evidence(
        FILES[1], dict(chain=connection, solutions_sha256=solutions, metrics=end),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(end, dict(sharp=523, witnesses=1046)))
    return base, second


if __name__ == "__main__":
    args = options(__doc__)
    verify_pair(HERE, NAMES, FILES, proof=proof, bridge=bridge, replay=replay,
                seal=seal, encode=encode, create=args.write)
    print("FormalGen strict pair passed on all 523 designs and 1046 rational witnesses")
