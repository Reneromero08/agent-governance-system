"""Shared verification for new two-mechanism Compass experiments.

FRAME: calibration. Replay and sealing remain experiment-specific.
"""
from pathlib import Path
import re
import subprocess

from FORMALGEN.formalgen import (
    NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
    certify_lean_source, find_lean_binary, generate_chain_reuse_lean,
    match_object_interfaces,
)
from FORMALGEN.formalgen.loader import mechanism_from_json
from FORMALGEN.formalgen.typing_and_feasibility import check_joint_feasibility


KERNEL = "lean_kernel_verified"
_ALLOWED = {"propext", "Quot.sound", "Classical.choice"}


def kernel(code):
    """Require a live, successful kernel check even when static auditing passed."""
    result = certify_lean_source(code, timeout_seconds=180)
    if not result.passed or result.status != KERNEL:
        raise ValueError((result.audit_errors, result.compiler_output[:1500]))
    return result


def dependencies(output, expected):
    """Require one axiom report per predeclared fully qualified theorem."""
    expected = tuple(expected)
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("Declare distinct theorem names")
    printed = {}
    for line in output.splitlines():
        match = re.fullmatch(r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[(.*)\])", line)
        if not match or match[1] in printed:
            raise ValueError(f"Unexpected or duplicate compiler message: {line}")
        deps = [] if match[2] is None else match[2].split(", ")
        if not set(deps) <= _ALLOWED:
            raise ValueError(f"Unexpected axioms: {deps}")
        printed[match[1]] = deps
    if set(printed) != set(expected):
        raise ValueError(f"Theorem report mismatch: {sorted(set(printed) ^ set(expected))}")
    return printed


def proof(path, expected):
    lean = find_lean_binary()
    if not lean:
        raise ValueError("A live Lean kernel is required")
    pin = Path(__file__).with_name("lean").joinpath("lean-toolchain").read_text().strip().split(":v")[-1]
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    if f"version {pin}," not in version:
        raise ValueError(f"Expected the Lab toolchain Lean {pin}")
    result = kernel(Path(path).read_text(encoding="utf-8"))
    return dict(version=version, dependencies=dependencies(result.compiler_output, expected),
                status=result.status, sha256=result.certificate_sha256, lock_sha256=result.lock_sha256)


def bridge(mechanisms, proof_ids):
    first, second = mechanisms
    out = first.object_map()[first.exit_object]
    inp = second.object_map()[second.entry_object]
    types = match_object_interfaces(out, inp)
    exact = check_joint_feasibility(out, inp, types.matched_bindings)
    if not (types.all_required_filled and exact.feasible and exact.exact_rational_verified
            and not exact.omitted_nonlinear_constraints):
        raise ValueError("Unverified mechanism boundary")
    chain = assemble_domain_chain_proof(mechanisms)
    if len(proof_ids) != 2 or chain.reused_proof_ids != tuple(proof_ids):
        raise ValueError("Disconnected proof IDs")
    code, _ = generate_chain_reuse_lean(chain)
    cert = kernel(code)
    return dict(chain_sha256=chain.certificate_sha256, kernel=cert.status,
                lean_lock_sha256=cert.lock_sha256, proof_ids=chain.reused_proof_ids,
                witness=chain.transfer_witnesses, exact_rational=exact.exact_rational_verified)


def checks(values, expected):
    """Produce FormalGen exact numerical checks from a declared metric mapping."""
    if not expected or not expected.keys() <= values.keys():
        raise ValueError("Expected nonempty metrics present in replay")
    return tuple(NumericalTestSpec(key, "Exact replay of " + key,
                                   lambda k=key: values[k], value, rel_tol=0)
                 for key, value in expected.items())


def verify_pair(*, source, theorems, files, proof_ids, names, replay, seal, encode, write=False):
    """Run the common verification sequence. Only publish to fresh evidence paths."""
    directory = Path(source).parent
    files, names = tuple(map(Path, files)), tuple(names)
    if len(files) != 2 or len(set(files)) != 2 or any(p.parent != directory for p in files):
        raise ValueError("Expected two local mechanism files")
    if len(names) != 2 or len(set(names)) != 2 or not all(re.fullmatch(r"[\w.-]+", n) for n in names):
        raise ValueError("Expected two distinct evidence names")
    paths = [directory / f"evidence_{n}.json" for n in names]
    if write and any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError("Refusing to replace existing evidence")
    direct = proof(source, theorems)
    mechanisms = [mechanism_from_json(p) for p in files]
    connection = bridge(mechanisms, proof_ids)
    evidence = seal(replay(), mechanisms, direct, connection)
    encoded = []
    for path, mechanism, obj in zip(paths, mechanisms, evidence, strict=True):
        status = obj["formalgen_certification"]
        if not (status["accepted"] and status["lean_status"] == KERNEL
                and status["mechanism_id"] == mechanism.mechanism_id):
            raise ValueError(f"Invalid certification for {path.name}")
        encoded.append((path, encode(obj)))
    for path, data in encoded:
        if write:
            with path.open("xb") as stream:
                stream.write(data)
        if path.read_bytes() != data:
            raise ValueError(f"Receipt differs: {path.name}")
    audit = audit_theory_directory(directory, mechanisms)
    if not (audit["strict_passed"] and audit["evidence_custody"]["valid_receipts"] == 2
            and audit["certified_chain_count"] == 1):
        raise ValueError((audit["strict_failures"], audit["certified_chain_count"], audit["evidence_custody"]))
    return audit
