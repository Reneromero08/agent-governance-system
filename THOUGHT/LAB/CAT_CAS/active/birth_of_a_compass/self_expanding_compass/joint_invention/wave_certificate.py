"""Certify the separation of the emitted signed spectra and the reversible table operation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms
"""
from base_joint import HERE, check, digest
from wave_readout import SIGNALS
from formalgen import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock
from verifier import AUDITOR, version


def source(bits):
    raw = (bits @ SIGNALS.T).T.tolist()
    keys = sorted([0]+[abs(a+513*b+513**2*c) for a, b, c in raw])
    code = (HERE/"Table.lean").read_text()
    check(code.count("def keys : List Nat := "+str(keys)+"\n") == 1 and len(keys) == 130,
          "Different emitted spectrum")
    return code


def certify(bits):
    code = source(bits)
    lock, key = extract_locked_skeleton(code)
    check(lock.count("PROOF_SLOT:") == 5 and verify_repair_preserves_lock(lock, code)[0],
          "Failed to preserve the lock")
    r = certify_lean_source(code, original_locked_source=lock)
    deps = {"sign": "propext, Quot.sound", "center": "propext, Classical.choice, Quot.sound"}
    expected = [f"'Table.{name}' "+(f"depends on axioms: [{deps[name]}]" if name in deps
                else "does not depend on any axioms")
                for name in ("separate", "sign", "center", "invisible", "undo")]
    check(r.passed and r.status == "lean_kernel_verified" and r.lock_sha256 == key and
          r.certificate_sha256 == digest(code.encode()) and r.compiler_output.splitlines() == expected,
          "Proof failed "+str(r.audit_errors)+r.compiler_output[:800])
    return dict(status=r.status, code=r.certificate_sha256, lock=key, checks=expected,
                auditor=AUDITOR, compiler=version())
