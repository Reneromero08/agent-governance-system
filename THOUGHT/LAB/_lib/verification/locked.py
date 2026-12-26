"""Verify named Lean declarations and negative controls against a reviewed statement lock."""
from hashlib import sha256
import re

from _lib.experiments import inputs
from _lib.verification import require_checks
from _lib import lean_replay


def check_lock(text, lock, slots, edits):
    """Every independent edit must change a locked region. A proof-only edit cannot count."""
    from FORMALGEN.formalgen import lean_certifier as cert

    require_checks()
    outline, actual = cert.extract_locked_skeleton(text)
    if (actual != lock or type(slots) is not int or slots <= 0
            or outline.count("<PROOF_SLOT:") != slots
            or not cert.verify_repair_preserves_lock(outline, text)[0]):
        raise ValueError("Statement lock or proof slot mismatch")
    rejected = []
    for old, new, count in edits:
        if (not old or old == new or type(count) is not int or count not in (-1, 1)
                or old not in text):
            raise ValueError("Inapplicable mutation")
        changed = text.replace(old, new, count)
        if cert.verify_repair_preserves_lock(outline, changed)[0]:
            raise ValueError("Mutation did not violate the statement lock")
        rejected.append(sha256(changed.encode()).hexdigest())
    if not rejected or len(set(rejected)) != len(rejected):
        raise ValueError("Expected distinct negative controls")
    return outline, rejected


def verify(root, source, digest, *, lock, slots, names, edits):
    """Compile only the reviewed original, never a mutated source or a historical driver."""
    require_checks()
    if not source.endswith(".lean") or not names or len(set(names)) != len(names):
        raise ValueError("Expected a source and unique ordered names")
    pins = {source: digest}
    data = inputs(root, pins)[source]
    report = verify_bytes(data, digest, lock=lock, slots=slots, names=names, edits=edits)
    if inputs(root, pins)[source] != data:
        raise ValueError("Source changed during verification")
    return dict(source=source, **report)


def verify_bytes(data, digest, *, lock, slots, names, edits):
    """Handle reviewed concatenated and embedded proofs with their own complete source pin."""
    from FORMALGEN.formalgen import lean_certifier as cert

    require_checks()
    if sha256(data).hexdigest() != digest or not names or len(set(names)) != len(names):
        raise ValueError("Invalid proof bytes or declaration set")
    text = data.decode("utf-8")
    outline, rejected = check_lock(text, lock, slots, edits)
    lean_replay.compiler("4.37.1")
    result = cert.certify_lean_source(text, original_locked_source=outline)
    found, errors = cert._parse_axiom_output(result.compiler_output)
    if (not result.passed or result.status != "lean_kernel_verified" or not result.lean_binary_available
            or result.audit_errors or result.certificate_sha256 != digest or result.lock_sha256 != lock
            or errors or found != list(names)):
        raise ValueError(f"Unverified declaration or certificate for {digest}: {result.audit_errors or errors or found}")
    return dict(sha256=digest, lock=lock, names=found, rejected=rejected,
                axioms=re.sub(r"\n[ \t]+", " ", result.compiler_output).splitlines())
