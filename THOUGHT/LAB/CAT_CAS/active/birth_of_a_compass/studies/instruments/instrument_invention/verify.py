"""Certify the invariant, relay and numerical replay using two linked receipts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesis of reversible instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import re
import subprocess
import sys

from run import HERE, RESULT, digest, encode, replay
from device import Device, STATES, require, paired
from posthoc import followup

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("barrier", "relay")
FILES = [HERE / f"instrument_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Instrument.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Instrument."+s for s in
            ("sealed", "single", "latent", "three", "relay_clean",
             "reverse_clean", "restored", "one_bit", "separates", "sweep_effect", "equivalent")},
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
    require(chain.reused_proof_ids == ("instrument_barrier:Instrument.sealed",
                                       "instrument_relay:Instrument.relay_clean"),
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


def seal(data, mechanisms, direct, connection):
    require(data["sha256"]["PROTOCOL.md"] ==
            "1e2ba40c3d1cd21855fdae69071fe913f24ef1301ed0cb573f481fc6ddc863ca",
            "Protocol differs from registration 1398d7dc")
    old = [paired(x, 4) for x in STATES]
    require(all(old.count(token) == 2 for token in old), "Unequal orbits")
    source = dict(states=len(STATES), pairs=len(old[0]))
    middle = dict(states=len(STATES), classes=len(set(old)), fiber_size=old.count(old[0]))

    arms = data["arms"]
    first, two, three, sealed = (arms[k] for k in ("one", "two", "three", "sealed"))
    sample = first["sample"]
    device = Device(1, sample["seed"])
    bits, joint = set(), set()
    for x in STATES:
        for r in device.dirts:
            _, z = device.trial(x, r, sample["word"], "proof")
            bit = ((z >> device.s) ^ (z >> device.t)) & 1
            require((z >> 4) == r and bit == ((x >> device.t) & 1), "Decoder failed")
            bits.add(bit)
            joint.add((old[x], bit))
    dest = dict(recovered=len(joint), extra_bits=(len(bits)-1).bit_length())
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    barriers = dict(**middle, sealed_choices=sealed["chosen"],
                    sealed_symmetric=sealed["asymmetric"].get(0, 0),
                    split_pairs=sum(a["primitive_splits"] for a in arms.values()))
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=barriers),
        numerical_tests=checks(barriers, dict(states=16, classes=8, fiber_size=2,
                sealed_choices=0, sealed_symmetric=32, split_pairs=0)))

    extra = followup(data)
    require(first["all_same_census"] and first["same_unique_pattern"] and
            sample["message"] == (0, 1, 0, 1), "No common pattern")
    values = dict(**dest, winners=sample["census"][4]["winner"],
                  damaged=sample["census"][3]["damaged_split"],
                  training=first["wins"], depth_two=two["wins"], depth_three=three["wins"],
                  random_two=two["baseline"], random_three=three["baseline"],
                  geometry=sum(a["geometry"] for a in arms.values()),
                  exact=sum(a["exact"] for a in arms.values()),
                  compressed=sum(e["matched"] for e in extra.values()),
                  restored=data["restored"], phases=data["phases"])
    for k, a in enumerate((first, two, three), 1):
        require(a["lengths"] == {(4, 10, 22)[k-1]: 32} and
                a["queries"] == {(936, 18, 24)[k-1]: 32} and
                data["minimum"][str(k)]["length"] == 4*k, "Cost mismatch")
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=values,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py"),
                       followup=extra, followup_sha256=digest(HERE / "posthoc.py"),
                       sample_audit=device.audit()),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(values, dict(recovered=16, extra_bits=1, winners=2, damaged=1,
            training=32, depth_two=32, depth_three=32, random_two=5, random_three=4,
            geometry=96, exact=96, compressed=96, restored=1299456, phases=8160)))
    for evidence in (base, final):
        status = evidence["formalgen_certification"]
        require(status["accepted"] and status["lean_status"] == KERNEL, "Certification failed")
    return base, final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate both receipts")
    args = parser.parse_args()
    direct = proof()
    mechanisms = [mechanism_from_json(f) for f in FILES]
    connection = bridge(mechanisms)
    data = replay()
    evidence = seal(data, mechanisms, direct, connection)
    for name, obj in zip(NAMES, evidence, strict=True):
        path = HERE / f"evidence_{name}.json"
        if args.write:
            path.write_bytes(encode(obj))
        require(path.read_bytes() == encode(obj), f"Receipt differs: {name}")
    audit = audit_theory_directory(HERE, mechanisms)
    require(audit["strict_passed"] and audit["evidence_custody"]["valid_receipts"] == 2
            and audit["certified_chain_count"] == 1, audit["strict_failures"])
    print("FormalGen strict audit passed with two receipts and one typed chain.")


if __name__ == "__main__":
    main()
