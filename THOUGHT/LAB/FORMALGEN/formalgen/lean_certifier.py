"""Lean 4 certificate generator, locked-statement repair guard, and axiom auditor.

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

import contextvars
import hashlib
import os
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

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
_LEAN_RESERVED_KEYWORDS = frozenset(
    {
        "end", "fun", "where", "match", "in", "let", "by", "do", "if", "then",
        "else", "with", "theorem", "lemma", "def", "structure", "class",
        "instance", "inductive", "namespace", "section", "open", "import",
        "set_option", "private", "protected", "noncomputable", "variable",
        "universe", "example", "have", "show", "from", "return", "for",
        "while", "mut", "try", "catch", "finally", "throw", "macro", "syntax",
        "elab", "notation", "infix", "prefix", "postfix", "sorry", "sorryAx",
        "admit", "axiom", "opaque", "unsafe", "extern", "partial",
        "native_decide", "trustCompiler", "csimp", "unsafeCast", "run_cmd",
        "run_elab", "run_meta", "addDecl", "addAndCompile", "modifyEnv",
        "setEnv", "skipKernelTC", "allowUnsafeReducibility", "ofReduceBool",
        "ofReduceNat", "reduceBool", "reduceNat", "implemented_by",
    }
)
_ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
_AXIOM_LINE_RE = re.compile(
    r"^'([^']+)' (?:does not depend on any axioms|depends on axioms: \[(.*)\])$"
)
_PRINT_AXIOMS_RE = re.compile(r"^\s*#print\s+axioms\s+(\S+)", re.MULTILINE)
_LEAN_VERSION_RE = re.compile(r"Lean \(version (\d+\.\d+\.\d+),")
_TOOLCHAIN_FILE = Path(__file__).resolve().parents[1] / "lean-toolchain"
_CAT_CAS_ROOT = _TOOLCHAIN_FILE.parents[1] / "CAT_CAS"
_HISTORICAL_REPLAY = ContextVar("formalgen_historical_replay", default=False)
_PINNED_VERSION_RE = re.compile(r"leanprover/lean4:v(\d+\.\d+\.\d+)$")
_VERSION_TUPLE_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")
_DECL_THEOREM_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:protected\s+)?(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_'.]*)"
)
_NAMESPACE_RE = re.compile(r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_'.]*)")
_SECTION_RE = re.compile(r"^\s*section(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?\b")
_END_RE = re.compile(r"^\s*end(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?\s*$")
_VERIFIED_LEAN_CACHE: Dict[Tuple[str, int, int, Optional[str]], bool] = {}
_VERIFIED_LEAN_LOCK = threading.Lock()
_DEFAULT_MAX_WORKERS = 12
_T = TypeVar("_T")
_R = TypeVar("_R")


def _lean_ident(raw: str) -> str:
    cleaned = _IDENT_RE.sub("_", raw).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"id_{cleaned}"
    if cleaned in _LEAN_RESERVED_KEYWORDS:
        cleaned = f"{cleaned}_kw"
    return cleaned


def _unique_ident_map(names: Sequence[str]) -> Dict[str, str]:
    """Map names to Lean identifiers, adding a deterministic hash suffix only on collision."""
    base = {name: _lean_ident(name) for name in names}
    counts: Dict[str, int] = {}
    for ident in base.values():
        counts[ident] = counts.get(ident, 0) + 1
    if all(c == 1 for c in counts.values()):
        return base
    used = {ident for ident, c in counts.items() if c == 1}
    resolved: Dict[str, str] = {}
    for name in names:
        ident = base[name]
        if counts[ident] == 1:
            resolved[name] = ident
            continue
        suffix = hashlib.sha256(name.encode("utf-8")).hexdigest()[:6]
        cand = f"{ident}_{suffix}"
        while cand in used:
            suffix = hashlib.sha256((name + cand).encode("utf-8")).hexdigest()[:6]
            cand = f"{ident}_{suffix}"
        used.add(cand)
        resolved[name] = cand
    return resolved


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
        if c == "r" and (i == 0 or not (code[i - 1].isalnum() or code[i - 1] in "_'")):
            k = i + 1
            while k < n and code[k] == "#":
                k += 1
            hashes = k - (i + 1)
            if hashes > 0 and k < n and code[k] == '"':
                close = '"' + ("#" * hashes)
                end = code.find(close, k + 1)
                j = n if end < 0 else end + len(close)
                out.append("".join("\n" if ch == "\n" else " " for ch in code[i:j]))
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


def equation_lock_sha256(point_lean: str) -> str:
    """Canonical SHA-256 of the executable Lean 4 equation proof (comments excluded)."""
    lines = [
        ln.rstrip()
        for ln in point_lean.splitlines()
        if ln.strip() and not ln.lstrip().startswith("--")
    ]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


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


def _emit_object_lean(obj: ObjectSpec, oid: Optional[str] = None) -> str:
    oid = oid or _lean_ident(obj.object_id)
    fids = _unique_ident_map([f.name for f in obj.fields])
    lines = [f"structure Obj_{oid} where"]
    for f in obj.fields:
        lines.append(f"  {fids[f.name]} : Float")
    lines.append("")
    preds: List[str] = []
    for f in obj.fields:
        fid = fids[f.name]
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


def _emit_morphism_lean(
    m: MorphismSpec,
    mid: Optional[str] = None,
    src: Optional[str] = None,
    dst: Optional[str] = None,
) -> str:
    mid = mid or _lean_ident(m.morphism_id)
    src = src or _lean_ident(m.src)
    dst = dst or _lean_ident(m.dst)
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
    oids = _unique_ident_map([obj.object_id for obj in mech.objects])
    mids = _unique_ident_map([m.morphism_id for m in mech.morphisms])
    parts: List[str] = [
        _comment(f"-- FormalGen Lean 4 Certificate for `{mech.mechanism_id}` ({mech.title})"),
        _comment(f"-- Source: {mech.source_ref} | Record SHA-256: {mech.sha256()}"),
        "set_option autoImplicit false",
        "",
        f"namespace FormalGen.{ns}",
        "",
    ]

    for obj in mech.objects:
        parts.append(_emit_object_lean(obj, oid=oids[obj.object_id]))
        parts.append("")

    for m in mech.morphisms:
        parts.append(
            _emit_morphism_lean(
                m,
                mid=mids[m.morphism_id],
                src=oids.get(m.src, _lean_ident(m.src)),
                dst=oids.get(m.dst, _lean_ident(m.dst)),
            )
        )
        parts.append("")

    # Emit mechanical 2-step composition lemma if consecutive morphisms exist
    if len(mech.morphisms) >= 2:
        m0 = mech.morphisms[0]
        next_ms = [m for m in mech.morphisms if m.src == m0.dst]
        if next_ms:
            m1 = next_ms[0]
            id0, id1 = mids[m0.morphism_id], mids[m1.morphism_id]
            s0 = oids.get(m0.src, _lean_ident(m0.src))
            d1 = oids.get(m1.dst, _lean_ident(m1.dst))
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


def _declared_theorems(stripped: str) -> List[str]:
    """Collect fully qualified non-private theorem/lemma names from stripped Lean source."""
    scopes: List[Tuple[str, List[str]]] = []
    decls: List[str] = []
    for line in stripped.splitlines():
        m_ns = _NAMESPACE_RE.match(line)
        if m_ns:
            scopes.append(("namespace", m_ns.group(1).split(".")))
            continue
        m_sec = _SECTION_RE.match(line)
        if m_sec:
            name = m_sec.group(1)
            scopes.append(("section", name.split(".") if name else []))
            continue
        m_end = _END_RE.match(line)
        if m_end:
            target = m_end.group(1).split(".") if m_end.group(1) else None
            if target is None:
                if scopes:
                    scopes.pop()
            else:
                rem = list(target)
                while rem and scopes:
                    kind, parts = scopes[-1]
                    if not parts:
                        scopes.pop()
                        continue
                    if len(rem) >= len(parts) and rem[-len(parts):] == parts:
                        rem = rem[:-len(parts)]
                        scopes.pop()
                    elif parts[-len(rem):] == rem:
                        scopes[-1] = (kind, parts[:-len(rem)])
                        rem = []
                    else:
                        break
            continue
        m_thm = _DECL_THEOREM_RE.match(line)
        if m_thm:
            prefix = [p for kind, parts in scopes if kind == "namespace" for p in parts]
            decls.append(".".join(prefix + [m_thm.group(1)]))
    return decls


def _parse_axiom_output(out: str) -> Tuple[List[str], List[str]]:
    """Require every Lean compiler output item to be a clean #print axioms report."""
    records: List[str] = []
    for raw_line in out.splitlines():
        if not raw_line.strip():
            continue
        if (
            records
            and raw_line[0].isspace()
            and records[-1].startswith("'")
            and "depends on axioms: [" in records[-1]
            and not records[-1].endswith("]")
        ):
            records[-1] = records[-1] + " " + raw_line.strip()
        else:
            records.append(raw_line)
    seen: List[str] = []
    errors: List[str] = []
    for rec in records:
        m = _AXIOM_LINE_RE.fullmatch(rec)
        if not m:
            errors.append(f"LEAN_KERNEL_OUTPUT: unexpected compiler message: {rec}")
            continue
        seen.append(m.group(1))
        if m.group(2) is not None:
            deps = [d.strip() for d in m.group(2).split(",") if d.strip()]
            bad = [d for d in deps if d not in _ALLOWED_AXIOMS]
            if bad:
                errors.append(
                    f"LEAN_AXIOM_ERROR: unexpected dependencies for {m.group(1)}: {', '.join(deps)}"
                )
    return seen, errors


@contextmanager
def historical_compass_replay():
    """Only for the original 4.35.0 receipt comparison in paired_replay.py."""
    token = _HISTORICAL_REPLAY.set(True)
    try:
        yield
    finally:
        _HISTORICAL_REPLAY.reset(token)


def pinned_lean_version() -> Optional[str]:
    """Require the FormalGen and shared Lean projects to agree on a stable release."""
    try:
        raw = _TOOLCHAIN_FILE.read_text(encoding="utf-8").strip()
        shared = (_CAT_CAS_ROOT / "_lib/lean/lean-toolchain").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None
    match = _PINNED_VERSION_RE.fullmatch(raw)
    if not match or raw != shared:
        return None
    return "4.35.0" if _HISTORICAL_REPLAY.get() else match.group(1)


def _toolchain_sort_key(tc_dir: Path) -> Tuple[int, Tuple[int, ...], str]:
    m = _VERSION_TUPLE_RE.search(tc_dir.name)
    if m:
        return (1, tuple(int(g) for g in m.groups()), tc_dir.name)
    return (0, (), tc_dir.name)


def _verify_lean_binary(candidate: str, expected_version: Optional[str]) -> bool:
    """Confirm candidate is an executable Lean binary matching the pinned version."""
    path = Path(candidate)
    if not path.is_file() or not os.access(path, os.X_OK):
        return False
    try:
        st = path.stat()
        resolved = str(path.resolve())
    except OSError:
        return False
    key = (resolved, st.st_mtime_ns, st.st_size, expected_version)
    with _VERIFIED_LEAN_LOCK:
        cached = _VERIFIED_LEAN_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [resolved, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        with _VERIFIED_LEAN_LOCK:
            _VERIFIED_LEAN_CACHE[key] = False
        return False
    m = _LEAN_VERSION_RE.search(proc.stdout or "")
    ok = (
        proc.returncode == 0
        and m is not None
        and (expected_version is None or m.group(1) == expected_version)
    )
    with _VERIFIED_LEAN_LOCK:
        _VERIFIED_LEAN_CACHE[key] = ok
    return ok


def default_lean_workers(workers: Optional[int] = None) -> int:
    """Resolve bounded worker count for concurrent Lean subprocess checks."""
    if workers is not None:
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError(f"workers must be a positive integer, got {workers!r}")
        return workers
    raw = os.environ.get("FORMALGEN_WORKERS", "").strip()
    if raw:
        try:
            parsed = int(raw)
        except ValueError as exc:
            raise ValueError(f"FORMALGEN_WORKERS must be a positive integer, got {raw!r}") from exc
        if parsed < 1:
            raise ValueError(f"FORMALGEN_WORKERS must be a positive integer, got {raw!r}")
        return parsed
    return max(1, min(os.cpu_count() or 1, _DEFAULT_MAX_WORKERS))


def map_parallel(
    fn: Callable[[_T], _R],
    items: Sequence[_T],
    *,
    workers: Optional[int] = None,
) -> List[_R]:
    """Execute ``fn`` over ``items`` concurrently while preserving order and ContextVars."""
    worker_count = default_lean_workers(workers)
    if worker_count <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    # Pre-warm the pinned Lean binary check once on the calling thread.
    find_lean_binary()
    pool_size = min(worker_count, len(items))
    with ThreadPoolExecutor(max_workers=pool_size) as pool:
        futures = [
            pool.submit(contextvars.copy_context().run, fn, item)
            for item in items
        ]
        return [fut.result() for fut in futures]


def find_lean_binary() -> Optional[str]:
    """Locate and version-verify Lean 4 across env override, PATH, ELAN_HOME/bin, and toolchains."""
    expected = pinned_lean_version()
    if expected is None:
        return None
    for env_key in ("THOUGHT_LEAN_BIN", "LEAN_BIN"):
        override = os.environ.get(env_key)
        if override:
            return override if _verify_lean_binary(override, expected) else None

    on_path = shutil.which("lean")
    if on_path and _verify_lean_binary(on_path, expected):
        return on_path

    elan_home = Path(os.environ.get("ELAN_HOME") or (Path.home() / ".elan"))
    exe_suffix = ".exe" if os.name == "nt" else ""
    direct = elan_home / "bin" / f"lean{exe_suffix}"
    if direct.is_file() and _verify_lean_binary(str(direct), expected):
        return str(direct)

    toolchains_dir = elan_home / "toolchains"
    if toolchains_dir.is_dir():
        preferred = toolchains_dir / f"leanprover--lean4---v{expected}" / "bin" / f"lean{exe_suffix}"
        if preferred.is_file() and _verify_lean_binary(str(preferred), expected):
            return str(preferred)
        for tc in sorted(toolchains_dir.iterdir(), key=_toolchain_sort_key, reverse=True):
            cand = tc / "bin" / f"lean{exe_suffix}"
            if cand.is_file() and _verify_lean_binary(str(cand), expected):
                return str(cand)
    return None


def certify_lean_source(
    lean_source: str,
    original_locked_source: Optional[str] = None,
    timeout_seconds: int = 30,
) -> LeanCertificationResult:
    """Audit and kernel-check a FormalGen Lean 4 certificate, failing closed without live Lean."""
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
            passed=False,
            status="audited_no_lean_binary",
            lean_binary_available=False,
            lock_sha256=lock_sha,
            certificate_sha256=cert_sha,
            audit_errors=("LEAN_UNAVAILABLE: live Lean kernel required; static audit only",),
            compiler_output="lean binary not found on PATH or ELAN_HOME/toolchains; static lock + axiom audit passed",
        )

    stripped = _strip_comments_and_strings(lean_source)
    explicit_prints = _PRINT_AXIOMS_RE.findall(stripped)
    injected_decls: List[str] = []
    stdin_source = lean_source
    if not explicit_prints:
        injected_decls = _declared_theorems(stripped)
        if injected_decls:
            queries = "\n".join(f"#print axioms _root_.{name}" for name in injected_decls)
            stdin_source = lean_source.rstrip() + "\n\n" + queries + "\n"

    try:
        proc = subprocess.run(
            [lean_bin, "--stdin"],
            input=stdin_source,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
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
    seen_decls, kernel_errors = _parse_axiom_output(out)
    if explicit_prints and len(seen_decls) != len(explicit_prints):
        kernel_errors.append(
            f"LEAN_AXIOM_ERROR: expected {len(explicit_prints)} axiom report(s), got {len(seen_decls)}"
        )
    elif injected_decls and sorted(seen_decls) != sorted(injected_decls):
        kernel_errors.append(
            f"LEAN_AXIOM_ERROR: theorem axiom report mismatch "
            f"(expected={sorted(injected_decls)}, got={sorted(seen_decls)})"
        )
    if kernel_errors:
        return LeanCertificationResult(
            passed=False,
            status="failed",
            lean_binary_available=True,
            lock_sha256=lock_sha,
            certificate_sha256=cert_sha,
            audit_errors=tuple(kernel_errors),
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
    seen_full, failures = _parse_axiom_output(result.compiler_output)
    seen = []
    for full_name in seen_full:
        m = re.fullmatch(r"FormalGen\.Point\.(check_\w+)", full_name)
        if not m:
            failures.append("unexpected theorem report: " + full_name)
            continue
        seen.append(m[1])
    if not expected or sorted(expected) != sorted(seen):
        failures.append("missing or duplicate theorem dependency report")
    if failures:
        return replace(result, status="failed", passed=False, audit_errors=tuple(failures))
    return result
