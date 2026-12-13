"""Lean 4.35 certificate generator, locked-statement repair guard, and axiom auditor.

Implements FormalGen's core anti-cheating verification contract:
  1. Emits Lean 4 definitions, domain predicates, morphism signatures, and
     domain-preservation / chain-reuse theorems aligned with
     THOUGHT/LAB/CAT_CAS/_lib/lean/lakefile.toml (`set_option autoImplicit false`).
  2. SHA-256 Locked-Statement Repair Guard: separates immutable definitions,
     assumptions, and theorem statements from editable `-- BEGIN_PROOF:<id>` ...
     `-- END_PROOF:<id>` tactic blocks. If a proof-repair agent edits a single
     token outside tactic blocks, verification FAILS CLOSED.
  3. Certificate Auditor: strictly rejects unfinished proofs (`sorry`, `admit`)
     and undeclared escapes (`axiom`, `opaque`, `unsafe`, `implemented_by`).
  4. Optional live `lean` binary execution when Lean 4 is installed on PATH,
     honestly distinguishing `lean_kernel_verified` from `audited_skeleton_only`.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .composer import CertifiedChainProof
from .schema import MechanismRecord, MorphismSpec, ObjectSpec

_PROOF_BLOCK_RE = re.compile(
    r"(-- BEGIN_PROOF:([A-Za-z0-9_]+)\n)(.*?)(\n[ \t]*-- END_PROOF:\2)",
    re.DOTALL,
)

_FORBIDDEN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("sorry", re.compile(r"\bsorry\b")),
    ("sorryAx", re.compile(r"\bsorryAx\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("axiom", re.compile(r"\baxiom\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("+native", re.compile(r"\+native\b")),
    ("ofReduceBool", re.compile(r"\bofReduceBool\b")),
    ("ofReduceNat", re.compile(r"\bofReduceNat\b")),
    ("trustCompiler", re.compile(r"\btrustCompiler\b")),
    ("reduceBool", re.compile(r"\breduceBool\b")),
    ("reduceNat", re.compile(r"\breduceNat\b")),
    ("implemented_by", re.compile(r"\bimplemented_by\b")),
    ("extern", re.compile(r"\bextern\b")),
    ("unsafe", re.compile(r"\bunsafe\b")),
    ("opaque", re.compile(r"\bopaque\b")),
    ("partial_def", re.compile(r"\bpartial\s+def\b")),
    ("debug", re.compile(r"\bdebug\.")),
    ("skipKernelTC", re.compile(r"\bskipKernelTC\b")),
    ("allowUnsafeReducibility", re.compile(r"\ballowUnsafeReducibility\b")),
    ("bootstrap", re.compile(r"\bbootstrap\.")),
    ("run_cmd", re.compile(r"\brun_cmd\b")),
    ("run_elab", re.compile(r"\brun_elab\b")),
    ("run_meta", re.compile(r"\brun_meta\b")),
    ("addDecl", re.compile(r"\baddDecl\b")),
    ("addAndCompile", re.compile(r"\baddAndCompile\b")),
    ("modifyEnv", re.compile(r"\bmodifyEnv\b")),
    ("setEnv", re.compile(r"\bsetEnv\b")),
    ("csimp", re.compile(r"\bcsimp\b")),
    ("unsafeCast", re.compile(r"\bunsafeCast\b")),
)

_IDENT_RE = re.compile(r"[^A-Za-z0-9_]")


def _lean_ident(raw: str) -> str:
    cleaned = _IDENT_RE.sub("_", raw).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"id_{cleaned}"
    return cleaned


def _strip_comments_and_strings(code: str) -> str:
    """Strip Lean `--` line comments, nested `/- ... -/` block comments, and literals.

    Preserves newlines and `-- BEGIN_PROOF:` / `-- END_PROOF:` lock delimiters.
    Adapted from google-research/symmetric-q-stability-lean (scripts/scan_forbidden.py, Apache-2.0).
    """
    out: List[str] = []
    i = 0
    n = len(code)
    depth = 0
    while i < n:
        c = code[i]
        if depth > 0:
            if code.startswith("/-", i):
                depth += 1
                out.append("  ")
                i += 2
                continue
            if code.startswith("-/", i):
                depth -= 1
                out.append("  ")
                i += 2
                continue
            out.append("\n" if c == "\n" else " ")
            i += 1
            continue
        if code.startswith("/-", i):
            depth = 1
            out.append("  ")
            i += 2
            continue
        if code.startswith("--", i):
            j = code.find("\n", i)
            j = n if j < 0 else j
            seg = code[i:j]
            if seg.startswith("-- BEGIN_PROOF:") or seg.startswith("-- END_PROOF:"):
                out.append(seg)
            else:
                out.append(" " * (j - i))
            i = j
            continue
        if c == '"':
            j = i + 1
            while j < n and code[j] != '"':
                j += 2 if code[j] == "\\" else 1
            seg = code[i : min(j + 1, n)]
            out.append("".join("\n" if ch == "\n" else " " for ch in seg))
            i = j + 1
            continue
        if c == "'" and i + 2 < n and (
            code[i + 2] == "'" or (code[i + 1] == "\\" and i + 3 < n and code[i + 3] == "'")
        ):
            j = i + (3 if code[i + 2] == "'" else 4)
            out.append(" " * (j - i))
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _strip_line_comments(code: str) -> str:
    """Backward-compatible alias for `_strip_comments_and_strings`."""
    return _strip_comments_and_strings(code)


def extract_locked_skeleton(lean_source: str) -> Tuple[str, str]:
    """Replace editable proof bodies with canonical placeholders and return (skeleton, sha256)."""
    skeleton = _PROOF_BLOCK_RE.sub(r"\1  <PROOF_SLOT:\2>\4", lean_source)
    norm = "\n".join(ln.rstrip() for ln in skeleton.strip().splitlines())
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    return norm, digest


def verify_repair_preserves_lock(original_lean: str, repaired_lean: str) -> Tuple[bool, str]:
    """Fail closed if a proof-repair candidate touched ANY definition, assumption, or theorem statement."""
    _, orig_hash = extract_locked_skeleton(original_lean)
    _, rep_hash = extract_locked_skeleton(repaired_lean)
    if orig_hash != rep_hash:
        return (
            False,
            f"LOCK_VIOLATION: repair mutated locked definitions/assumptions/theorem statement "
            f"(expected={orig_hash[:16]}, got={rep_hash[:16]})",
        )
    return True, orig_hash


def audit_lean_certificate(lean_source: str) -> List[str]:
    """Reject unfinished proofs (`sorry`/`admit`) or extra axioms/unsafe escapes."""
    errors: List[str] = []
    stripped = _strip_line_comments(lean_source)
    for label, pat in _FORBIDDEN_PATTERNS:
        if pat.search(stripped):
            errors.append(f"LEAN_AUDIT_FAIL: forbidden construct `{label}` detected in certificate")
    if "set_option autoImplicit false" not in stripped:
        errors.append("LEAN_AUDIT_FAIL: missing `set_option autoImplicit false` header")
    return errors


def _comment(text: str) -> str:
    return " ".join(text.splitlines())


def _emit_object_lean(obj: ObjectSpec) -> str:
    oid = _lean_ident(obj.object_id)
    lines = [f"structure Obj_{oid} where"]
    for f in obj.fields:
        fid = _lean_ident(f.name)
        lines.append(f"  {fid} : Float")
    lines.append("")
    preds: List[str] = []
    for f in obj.fields:
        fid = _lean_ident(f.name)
        if f.lower is not None:
            op = "<" if f.strict_lower else "<="
            preds.append(f"({f.lower!r} {op} s.{fid})")
        if f.upper is not None:
            op = "<" if f.strict_upper else "<="
            preds.append(f"(s.{fid} {op} {f.upper!r})")
    body = " /\\ ".join(preds) if preds else "True"
    lines.append(f"def Domain_{oid} (s : Obj_{oid}) : Prop :=")
    lines.append(f"  {body}")
    return "\n".join(lines)


def _emit_morphism_lean(m: MorphismSpec) -> str:
    mid = _lean_ident(m.morphism_id)
    src = _lean_ident(m.src)
    dst = _lean_ident(m.dst)
    lines = [
        _comment(f"-- Law `{m.morphism_id}` (provenance: {m.provenance}; expr: {m.law_expr})"),
        f"structure Law_{mid} where",
        f"  run : Obj_{src} -> Obj_{dst}",
        f"  domain_ok : forall x : Obj_{src}, Domain_{src} x -> Domain_{dst} (run x)",
        "",
        f"theorem {mid}_domain_preserved (f : Law_{mid}) (x : Obj_{src}) (hx : Domain_{src} x) :",
        f"    Domain_{dst} (f.run x) := by",
        f"-- BEGIN_PROOF:{mid}_domain_preserved",
        f"  exact f.domain_ok x hx",
        f"-- END_PROOF:{mid}_domain_preserved",
    ]
    return "\n".join(lines)


def generate_mechanism_lean(mech: MechanismRecord) -> Tuple[str, str]:
    """Emit the v1 conditional skeleton. The pipeline checks equation points separately."""
    ns = _lean_ident(mech.mechanism_id)
    parts: List[str] = [
        _comment(f"-- FormalGen Lean 4 Certificate for `{mech.mechanism_id}` ({mech.title})"),
        _comment(f"-- Source: {mech.source_ref} | Record SHA-256: {mech.sha256()}"),
        "set_option autoImplicit false",
        "",
        f"namespace FormalGen.{ns}",
        "",
    ]

    for obj in mech.objects:
        parts.append(_emit_object_lean(obj))
        parts.append("")

    for m in mech.morphisms:
        parts.append(_emit_morphism_lean(m))
        parts.append("")

    # Emit mechanical 2-step composition lemma if consecutive morphisms exist
    mmap = mech.morphism_map()
    if len(mech.morphisms) >= 2:
        m0 = mech.morphisms[0]
        next_ms = [m for m in mech.morphisms if m.src == m0.dst]
        if next_ms:
            m1 = next_ms[0]
            id0, id1 = _lean_ident(m0.morphism_id), _lean_ident(m1.morphism_id)
            s0, d1 = _lean_ident(m0.src), _lean_ident(m1.dst)
            parts.extend(
                [
                    f"theorem compose_{id0}_{id1}_domain_preserved",
                    f"    (f : Law_{id0}) (g : Law_{id1})",
                    f"    (x : Obj_{s0}) (hx : Domain_{s0} x) :",
                    f"    Domain_{d1} (g.run (f.run x)) := by",
                    f"-- BEGIN_PROOF:compose_{id0}_{id1}",
                    f"  exact g.domain_ok (f.run x) (f.domain_ok x hx)",
                    f"-- END_PROOF:compose_{id0}_{id1}",
                    "",
                ]
            )

    parts.append(f"end FormalGen.{ns}")
    lean_code = "\n".join(parts) + "\n"
    _, lock_sha = extract_locked_skeleton(lean_code)
    return lean_code, lock_sha


def generate_chain_reuse_lean(chain: CertifiedChainProof) -> Tuple[str, str]:
    """Emit zero-search domain-preservation Lean 4 theorem assembling a multi-mechanism chain."""
    cid = _lean_ident("_".join(chain.mechanisms))
    steps = list(chain.morphism_steps)
    n = len(steps)
    lines = [
        _comment(f"-- FormalGen Proof-Reuse Chain Certificate: {chain.chain_id}"),
        f"-- Chain SHA-256: {chain.certificate_sha256}",
        "set_option autoImplicit false",
        "",
        f"namespace FormalGen.Chain_{cid}",
        "",
        "theorem chain_domain_preserved",
    ]
    # Generic polymorphic chain composition theorem matching exact step count
    type_params = " ".join(f"(X{i} : Type)" for i in range(n + 1))
    dom_params = " ".join(f"(D{i} : X{i} -> Prop)" for i in range(n + 1))
    fn_params = " ".join(f"(f{i} : X{i} -> X{i + 1})" for i in range(n))
    pf_params = " ".join(
        f"(h{i} : forall x : X{i}, D{i} x -> D{i + 1} (f{i} x))" for i in range(n)
    )
    nested_apply = "x0"
    for i in range(n):
        nested_apply = f"f{i} ({nested_apply})"
    nested_proof = "hx0"
    for i in range(n):
        nested_proof = f"h{i} _ ({nested_proof})"

    lines.extend(
        [
            f"    {type_params}",
            f"    {dom_params}",
            f"    {fn_params}",
            f"    {pf_params}",
            "    (x0 : X0) (hx0 : D0 x0) :",
            f"    D{n} ({nested_apply}) := by",
            f"-- BEGIN_PROOF:chain_{cid}",
            f"  exact {nested_proof}",
            f"-- END_PROOF:chain_{cid}",
            "",
            f"end FormalGen.Chain_{cid}",
            "",
        ]
    )
    code = "\n".join(lines)
    _, lock_sha = extract_locked_skeleton(code)
    return code, lock_sha


@dataclass(frozen=True)
class LeanCertificationResult:
    passed: bool
    status: str  # "lean_kernel_verified" | "audited_no_lean_binary" | "failed"
    lean_binary_available: bool
    lock_sha256: str
    certificate_sha256: str
    audit_errors: Tuple[str, ...]
    compiler_output: str


def find_lean_binary() -> Optional[str]:
    """Locate Lean 4 binary across env override, PATH, ELAN_HOME/bin, and ELAN_HOME/toolchains."""
    for env_key in ("THOUGHT_LEAN_BIN", "LEAN_BIN"):
        override = os.environ.get(env_key)
        if override and Path(override).is_file():
            return override
    on_path = shutil.which("lean")
    if on_path:
        return on_path

    elan_home = Path(os.environ.get("ELAN_HOME") or (Path.home() / ".elan"))
    exe_suffix = ".exe" if os.name == "nt" else ""
    direct = elan_home / "bin" / f"lean{exe_suffix}"
    if direct.is_file():
        return str(direct)

    toolchains_dir = elan_home / "toolchains"
    if toolchains_dir.is_dir():
        # Prefer the CAT_CAS pinned toolchain when present (e.g. leanprover/lean4:v4.35.0)
        lab_root = Path(__file__).resolve().parents[2]
        tc_file = lab_root / "CAT_CAS" / "_lib" / "lean" / "lean-toolchain"
        if tc_file.is_file():
            raw = tc_file.read_text(encoding="utf-8").strip()
            if raw:
                slug = raw.replace("/", "--").replace(":", "---")
                cand = toolchains_dir / slug / "bin" / f"lean{exe_suffix}"
                if cand.is_file():
                    return str(cand)
        for tc in sorted(toolchains_dir.iterdir(), reverse=True):
            cand = tc / "bin" / f"lean{exe_suffix}"
            if cand.is_file():
                return str(cand)
    return None


def certify_lean_source(
    lean_source: str,
    original_locked_source: Optional[str] = None,
    timeout_seconds: int = 30,
) -> LeanCertificationResult:
    """Audit (and kernel-check if `lean` is installed) a FormalGen Lean 4 certificate."""
    audit_errs = list(audit_lean_certificate(lean_source))
    _, lock_sha = extract_locked_skeleton(lean_source)
    cert_sha = hashlib.sha256(lean_source.encode("utf-8")).hexdigest()
    lean_bin = find_lean_binary()

    if original_locked_source is not None:
        ok_lock, msg = verify_repair_preserves_lock(original_locked_source, lean_source)
        if not ok_lock:
            audit_errs.append(msg)

    if audit_errs:
        return LeanCertificationResult(
            passed=False,
            status="failed",
            lean_binary_available=lean_bin is not None,
            lock_sha256=lock_sha,
            certificate_sha256=cert_sha,
            audit_errors=tuple(audit_errs),
            compiler_output="",
        )

    if lean_bin is None:
        return LeanCertificationResult(
            passed=True,
            status="audited_no_lean_binary",
            lean_binary_available=False,
            lock_sha256=lock_sha,
            certificate_sha256=cert_sha,
            audit_errors=(),
            compiler_output="lean binary not found on PATH or ELAN_HOME/toolchains; static lock + axiom audit passed",
        )

    try:
        proc = subprocess.run(
            [lean_bin, "--stdin"],
            input=lean_source,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        # Keep the failed row in graph reports. A process failure must neither
        # abort the remaining checks nor count as a successful static audit.
        message = (f"LEAN_TIMEOUT: exceeded {timeout_seconds}s" if isinstance(exc, subprocess.TimeoutExpired)
                   else f"LEAN_EXEC_ERROR: {exc}")
        return LeanCertificationResult(
            passed=False, status="failed", lean_binary_available=True,
            lock_sha256=lock_sha, certificate_sha256=cert_sha,
            audit_errors=(message,), compiler_output="",
        )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    if proc.returncode != 0:
        return LeanCertificationResult(
            passed=False,
            status="failed",
            lean_binary_available=True,
            lock_sha256=lock_sha,
            certificate_sha256=cert_sha,
            audit_errors=(f"LEAN_KERNEL_ERROR: exit={proc.returncode}",),
            compiler_output=out,
        )
    return LeanCertificationResult(
        passed=True,
        status="lean_kernel_verified",
        lean_binary_available=True,
        lock_sha256=lock_sha,
        certificate_sha256=cert_sha,
        audit_errors=(),
        compiler_output=out,
    )


def certify_point(source: str, *, timeout_seconds: int = 30) -> LeanCertificationResult:
    """Require one clean axiom report per generated arithmetic theorem."""
    result = certify_lean_source(source, timeout_seconds=timeout_seconds)
    if result.status != "lean_kernel_verified":
        return result
    expected = re.findall(r"^theorem (check_\w+) :", source, re.MULTILINE)
    seen = []
    failures = []
    for line in result.compiler_output.splitlines():
        m = re.fullmatch(
            r"'FormalGen\.Point\.(check_\w+)' (?:does not depend on any axioms|depends on axioms: \[(.*)\])",
            line,
        )
        if not m:
            failures.append("unexpected compiler message: " + line)
            continue
        seen.append(m[1])
        if m[2] and set(m[2].split(", ")) - {"propext", "Classical.choice", "Quot.sound"}:
            failures.append("unexpected dependencies: " + m[2])
    if not expected or sorted(expected) != sorted(seen):
        failures.append("missing or duplicate theorem dependency report")
    if failures:
        return replace(result, status="failed", passed=False, audit_errors=tuple(failures))
    return result
