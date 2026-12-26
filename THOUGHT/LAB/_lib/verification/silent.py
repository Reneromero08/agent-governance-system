"""Replay pinned silent Lean sources and compare complete axiom lists with a stricter companion."""
from hashlib import sha256

from _lib import lean_replay
from _lib.verification import reports, require_checks

MISSING = "LEAN_AUDIT_FAIL: missing `set_option autoImplicit false` header"


def verify(data, pin, namespace, *, numbered, helpers):
    """Check the original unchanged, then add only queries and the explicit binder policy in memory."""
    from FORMALGEN.formalgen import lean_certifier as cert

    require_checks()
    if sha256(data).hexdigest() != pin or not data.isascii():
        raise ValueError("Unexpected silent proof input")
    text = data.decode("ascii")
    original_audit = cert.audit_lean_certificate(text)
    if original_audit != [MISSING]:
        raise ValueError(f"Unexpected original audit: {original_audit}")
    declared = cert._declared_theorems(cert._strip_comments_and_strings(text))
    main = [name for name in declared if name.startswith(namespace + ".thm")]
    other = [name for name in declared if name not in main]
    if (not main or len(main) != numbered or other != list(helpers)
            or len(set(declared)) != len(declared)
            or any(not n.startswith(f"{namespace}.thm{i}_") for i, n in enumerate(main, 1))):
        raise ValueError("Unexpected declaration inventory")
    binary = lean_replay.compiler("4.37.1")
    result = lean_replay.compile_source(binary, text)
    if result.returncode or result.stdout or result.stderr:
        raise ValueError("Original Lean source did not compile silently")
    queries = "".join(f"#print axioms {name}\n" for name in declared)
    queried = data + b"\n" + queries.encode("ascii")
    strict = b"set_option autoImplicit false\n" + queried
    if cert.audit_lean_certificate(strict.decode("ascii")):
        raise ValueError("Strict companion failed the FormalGen audit")
    baseline, companion = [reports(binary, code, expected=len(declared)) for code in (queried, strict)]
    if (baseline["names"] != declared or companion["names"] != declared
            or baseline["axioms"] != companion["axioms"]):
        raise ValueError("Companion changed a declaration or dependency")
    return dict(original_sha256=pin, original_kernel="silent", original_audit=original_audit,
                queried=baseline, companion=companion, numbered=main, helpers=other)
