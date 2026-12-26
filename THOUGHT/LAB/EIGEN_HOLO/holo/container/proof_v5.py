"""proof_v5.py - Phase 8 Pillar 4: Ed25519 Asymmetric Signing & Proof-Carrying .holo Envelopes.

Turns any `.holo` v5 (HFS5) drive into a self-verifying, tamper-evident scientific artifact:
  - Asymmetric Ed25519 signing of `(target_generation, target_super_root_sha256,
    proof_bundle_sha256, signer_id)` using `cryptography`.
  - First-class `proof_bundle` slot sealing Lean 4.37.1 / FormalGen axiom-audit receipts,
    negative-control results, and deterministic replay commands directly inside the Merkle tree.
  - Fail-closed verification (`HoloIntegrityError`, `rc=-12`) on wrong public key, tampered
    signature, post-signature weight/page mutation, missing/unexecuted Lean 4.37.1 receipt,
    forbidden Lean axioms, or failed controls.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .holo_v5 import HoloDriveV5
from .records_v5 import HoloIntegrityError
from .spec_v5 import HFS5_TAMPER_DETECTED, canonical_json_bytes, sha256_hex

PROOF_SLOT_GROUP = "__hfs5_proof__"
SIG_SLOT_GROUP = "__hfs5_sig__"
PINNED_LEAN_VERSION = "4.37.1"
ALLOWED_LEAN_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

_LEAN_VERSION_RE = re.compile(r"Lean \(version (\d+\.\d+\.\d+),")
_TOOLCHAIN_VER_RE = re.compile(r"^(?:leanprover/lean4:)?v?(\d+\.\d+\.\d+)$")
_AXIOM_LINE_RE = re.compile(
    r"^'([^']+)' (?:does not depend on any axioms|depends on axioms: \[(.*)\])$"
)
_PRINT_AXIOMS_RE = re.compile(r"^\s*#print\s+axioms\s+(\S+)", re.MULTILINE)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_DECL_THEOREM_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:protected\s+)?(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_'.]*)"
)
_NAMESPACE_RE = re.compile(r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_'.]*)")
_SECTION_RE = re.compile(r"^\s*section(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?\b")
_END_RE = re.compile(r"^\s*end(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?\s*$")

_FORBIDDEN_LEAN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("sorry", re.compile(r"\bsorry\b")),
    ("sorryAx", re.compile(r"\bsorryAx\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("axiom", re.compile(r"\baxiom\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("bv_decide", re.compile(r"\bbv_decide\b")),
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
    ("#eval", re.compile(r"#eval\b")),
)


def _is_strict_int(val: Any) -> bool:
    return type(val) is int


def normalize_lean_toolchain(raw: Any) -> Optional[str]:
    """Normalize a Lean toolchain specifier to strict `X.Y.Z`, or None if malformed."""
    if not isinstance(raw, str):
        return None
    m = _TOOLCHAIN_VER_RE.fullmatch(raw.strip())
    return m.group(1) if m else None


def verify_lean_binary_version(
    candidate: Path,
    expected_version: str = PINNED_LEAN_VERSION,
) -> Optional[str]:
    """Verify `candidate` is an executable Lean binary matching `expected_version`."""
    path = Path(candidate)
    if not path.is_file() or not os.access(path, os.X_OK):
        return None
    try:
        resolved = str(path.resolve())
        proc = subprocess.run(
            [resolved, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=10.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    m = _LEAN_VERSION_RE.search(proc.stdout or "")
    if m is None:
        return None
    ver = m.group(1)
    if expected_version and ver != expected_version:
        return None
    return ver


def find_verified_lean_binary(
    explicit: Optional[Path] = None,
    expected_version: str = PINNED_LEAN_VERSION,
    fallback_candidates: Sequence[Path] = (),
) -> Optional[Path]:
    """Locate a version-verified Lean binary; fail closed (return None) if none matches."""
    if explicit is not None:
        p = Path(explicit)
        return p if verify_lean_binary_version(p, expected_version) else None

    for env_key in ("THOUGHT_LEAN_BIN", "LEAN_BIN"):
        override = os.environ.get(env_key, "").strip()
        if override:
            p = Path(override)
            return p if verify_lean_binary_version(p, expected_version) else None

    elan_home = Path(os.environ.get("ELAN_HOME") or (Path.home() / ".elan"))
    exe_suffix = ".exe" if os.name == "nt" else ""
    candidates: List[Path] = [
        elan_home / "toolchains" / f"leanprover--lean4---v{expected_version}" / "bin" / f"lean{exe_suffix}",
        *(Path(c) for c in fallback_candidates),
    ]
    on_path = shutil.which("lean")
    if on_path:
        candidates.append(Path(on_path))
    candidates.append(elan_home / "bin" / f"lean{exe_suffix}")

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        if verify_lean_binary_version(cand, expected_version):
            return cand
    return None


def _strip_lean_comments_and_strings(code: str) -> str:
    """Strip `--` comments, nested `/- ... -/` block comments, and string/char literals."""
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


def _declared_lean_theorems(stripped: str) -> List[str]:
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


def parse_lean_axiom_output(out: str) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Strictly parse Lean `#print axioms` stdout.

    Every non-empty line MUST be a clean `#print axioms` record; any warning or unexpected
    compiler message fails closed. Returns `(records, reported_names, forbidden_axioms, errors)`.
    """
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
            records.append(raw_line.strip())

    reported_names: List[str] = []
    forbidden_axioms: List[str] = []
    errors: List[str] = []
    for rec in records:
        m = _AXIOM_LINE_RE.fullmatch(rec)
        if not m:
            errors.append(f"unexpected Lean compiler output: {rec}")
            continue
        thm_name = m.group(1)
        reported_names.append(thm_name)
        if m.group(2) is not None:
            deps = [d.strip() for d in m.group(2).split(",") if d.strip()]
            bad = [d for d in deps if d not in ALLOWED_LEAN_AXIOMS]
            for ax in bad:
                if ax not in forbidden_axioms:
                    forbidden_axioms.append(ax)
            if bad:
                errors.append(f"forbidden axioms for {thm_name}: {', '.join(bad)}")
    return records, reported_names, forbidden_axioms, errors


def verify_lean_source_file(
    lean_path: Path,
    lean_bin: Optional[Path] = None,
    expected_version: str = PINNED_LEAN_VERSION,
    min_theorems: int = 1,
    timeout_sec: float = 120.0,
    fallback_candidates: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Fail-closed static + live Lean kernel verification and axiom audit of a `.lean` file.

    Never returns `ok=True` unless a version-verified Lean compiler actually executes the exact
    hashed bytes cleanly (`returncode == 0`, zero warnings/stderr, zero forbidden constructs,
    zero forbidden axioms, and 1-to-1 axiom audit coverage for every declared theorem).
    """
    lp = Path(lean_path)
    if not lp.is_file():
        raise FileNotFoundError(f"Lean source not found: {lp}")
    raw_bytes = lp.read_bytes()
    text = raw_bytes.decode("utf-8")
    non_ascii = sum(1 for b in raw_bytes if b > 127)
    digest = hashlib.sha256(raw_bytes).hexdigest()

    stripped = _strip_lean_comments_and_strings(text)
    forbidden_constructs = [
        label for label, pat in _FORBIDDEN_LEAN_PATTERNS if pat.search(stripped)
    ]
    zero_sorry = "sorry" not in forbidden_constructs and "sorryAx" not in forbidden_constructs
    zero_native_decide = "native_decide" not in forbidden_constructs
    zero_bv_decide = "bv_decide" not in forbidden_constructs
    declared_theorems = _declared_lean_theorems(stripped)
    expected_prints = _PRINT_AXIOMS_RE.findall(stripped)

    lbin = find_verified_lean_binary(
        explicit=lean_bin,
        expected_version=expected_version,
        fallback_candidates=fallback_candidates,
    )
    if lbin is None:
        return {
            "lean_file": str(lp),
            "lean_bin": None,
            "lean_toolchain": expected_version,
            "lean_version": None,
            "sha256": digest,
            "source_sha256": digest,
            "elapsed_sec": 0.0,
            "returncode": None,
            "stderr_lines": [],
            "warning_count": None,
            "non_ascii_bytes": non_ascii,
            "zero_sorry": zero_sorry,
            "zero_native_decide": zero_native_decide,
            "zero_bv_decide": zero_bv_decide,
            "forbidden_source_constructs": forbidden_constructs,
            "n_declared_theorems": len(declared_theorems),
            "n_theorems": len(declared_theorems),
            "n_axiom_reports": 0,
            "zero_sorryAx": False,
            "zero_nonstandard_axioms": False,
            "axioms_allowed": sorted(ALLOWED_LEAN_AXIOMS),
            "forbidden_axioms": [],
            "axiom_reports": [],
            "parse_errors": [f"Verified Lean {expected_version} binary unavailable"],
            "lean_executed": False,
            "ok": False,
            "error": f"Verified Lean {expected_version} binary unavailable",
        }

    verified_ver = verify_lean_binary_version(lbin, expected_version)
    if verified_ver != expected_version:
        return {
            "lean_file": str(lp),
            "lean_bin": str(lbin),
            "lean_toolchain": expected_version,
            "lean_version": verified_ver,
            "sha256": digest,
            "source_sha256": digest,
            "elapsed_sec": 0.0,
            "returncode": None,
            "stderr_lines": [],
            "warning_count": None,
            "non_ascii_bytes": non_ascii,
            "zero_sorry": zero_sorry,
            "zero_native_decide": zero_native_decide,
            "zero_bv_decide": zero_bv_decide,
            "forbidden_source_constructs": forbidden_constructs,
            "n_declared_theorems": len(declared_theorems),
            "n_theorems": len(declared_theorems),
            "n_axiom_reports": 0,
            "zero_sorryAx": False,
            "zero_nonstandard_axioms": False,
            "axioms_allowed": sorted(ALLOWED_LEAN_AXIOMS),
            "forbidden_axioms": [],
            "axiom_reports": [],
            "parse_errors": [f"Lean binary version mismatch: expected {expected_version}, got {verified_ver}"],
            "lean_executed": False,
            "ok": False,
            "error": f"Lean binary version mismatch: expected {expected_version}, got {verified_ver}",
        }

    env = dict(os.environ)
    env.pop("LEAN_PATH", None)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(lbin.resolve()), "--stdin"],
            input=text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            check=False,
            timeout=timeout_sec,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "lean_file": str(lp),
            "lean_bin": str(lbin),
            "lean_toolchain": expected_version,
            "lean_version": verified_ver,
            "sha256": digest,
            "source_sha256": digest,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "returncode": None,
            "stderr_lines": [str(exc)],
            "warning_count": None,
            "non_ascii_bytes": non_ascii,
            "zero_sorry": zero_sorry,
            "zero_native_decide": zero_native_decide,
            "zero_bv_decide": zero_bv_decide,
            "forbidden_source_constructs": forbidden_constructs,
            "n_declared_theorems": len(declared_theorems),
            "n_theorems": len(declared_theorems),
            "n_axiom_reports": 0,
            "zero_sorryAx": False,
            "zero_nonstandard_axioms": False,
            "axioms_allowed": sorted(ALLOWED_LEAN_AXIOMS),
            "forbidden_axioms": [],
            "axiom_reports": [],
            "parse_errors": [f"Lean execution error: {exc}"],
            "lean_executed": False,
            "ok": False,
            "error": f"Lean execution error: {exc}",
        }
    elapsed = round(time.perf_counter() - t0, 3)

    stdout_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    stderr_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
    warning_lines = [ln for ln in stdout_lines + stderr_lines if "warning:" in ln]

    axiom_reports, reported_names, forbidden_axioms, parse_errors = parse_lean_axiom_output(proc.stdout)

    decl_errors: List[str] = []
    if len(declared_theorems) < int(min_theorems):
        decl_errors.append(
            f"expected at least {min_theorems} declared theorems, found {len(declared_theorems)}"
        )
    if len(expected_prints) != len(declared_theorems):
        decl_errors.append(
            f"#print axioms count ({len(expected_prints)}) != declared theorems ({len(declared_theorems)})"
        )
    if len(reported_names) != len(expected_prints):
        decl_errors.append(
            f"axiom report count ({len(reported_names)}) != #print axioms count ({len(expected_prints)})"
        )
    if len(set(reported_names)) != len(reported_names):
        decl_errors.append("duplicate theorem names in Lean #print axioms output")
    if set(reported_names) != set(declared_theorems):
        decl_errors.append("Lean #print axioms output does not cover exact declared theorem set")
    if len(reported_names) == len(expected_prints):
        for actual, req in zip(reported_names, expected_prints):
            if actual != req and not actual.endswith("." + req):
                decl_errors.append(f"Lean declaration order mismatch: expected {req}, got {actual}")
                break

    all_errors = list(parse_errors) + decl_errors
    has_sorry_ax = "sorryAx" in forbidden_axioms or any("sorryAx" in r for r in axiom_reports)
    has_nonstandard_ax = len(forbidden_axioms) > 0

    ok = bool(
        proc.returncode == 0
        and len(stderr_lines) == 0
        and len(warning_lines) == 0
        and non_ascii == 0
        and len(forbidden_constructs) == 0
        and not has_sorry_ax
        and not has_nonstandard_ax
        and len(all_errors) == 0
        and len(declared_theorems) >= int(min_theorems)
        and len(axiom_reports) == len(declared_theorems)
    )
    err_msg = ""
    if not ok:
        if proc.returncode != 0:
            err_msg = f"Lean exited with rc={proc.returncode}"
        elif stderr_lines:
            err_msg = f"Lean emitted stderr: {stderr_lines[0]}"
        elif warning_lines:
            err_msg = f"Lean emitted warning: {warning_lines[0]}"
        elif forbidden_constructs:
            err_msg = f"Forbidden Lean source constructs: {', '.join(forbidden_constructs)}"
        elif all_errors:
            err_msg = all_errors[0]
        else:
            err_msg = "Lean verification failed invariant check"

    return {
        "lean_file": str(lp),
        "lean_bin": str(lbin),
        "lean_toolchain": verified_ver,
        "lean_version": verified_ver,
        "sha256": digest,
        "source_sha256": digest,
        "elapsed_sec": elapsed,
        "returncode": int(proc.returncode),
        "stderr_lines": stderr_lines,
        "warning_count": len(warning_lines),
        "non_ascii_bytes": non_ascii,
        "zero_sorry": zero_sorry,
        "zero_native_decide": zero_native_decide,
        "zero_bv_decide": zero_bv_decide,
        "forbidden_source_constructs": forbidden_constructs,
        "n_declared_theorems": len(declared_theorems),
        "n_theorems": len(declared_theorems),
        "n_axiom_reports": len(axiom_reports),
        "zero_sorryAx": not has_sorry_ax,
        "zero_nonstandard_axioms": not has_nonstandard_ax,
        "axioms_allowed": sorted(ALLOWED_LEAN_AXIOMS),
        "forbidden_axioms": forbidden_axioms,
        "axiom_reports": axiom_reports,
        "parse_errors": all_errors,
        "lean_executed": True,
        "ok": ok,
        "error": err_msg,
    }


def validate_lean_receipt(
    lean_receipt: Any,
    expected_version: str = PINNED_LEAN_VERSION,
    expected_source_sha256: Optional[str] = None,
    min_theorems: int = 1,
) -> Dict[str, Any]:
    """Fail-closed validation of a sealed Lean execution receipt.

    Raises `HoloIntegrityError(rc=HFS5_TAMPER_DETECTED)` if Lean did not execute cleanly
    on the pinned version with zero forbidden axioms, zero warnings, and full theorem coverage.
    """
    if not isinstance(lean_receipt, dict) or not lean_receipt:
        raise HoloIntegrityError(
            "Proof bundle missing executed Lean verification receipt",
            rc=HFS5_TAMPER_DETECTED,
        )

    raw_forbidden = lean_receipt.get("forbidden_axioms")
    if raw_forbidden is not None:
        if not isinstance(raw_forbidden, list):
            raise HoloIntegrityError(
                "Proof bundle lean_receipt.forbidden_axioms must be a list",
                rc=HFS5_TAMPER_DETECTED,
            )
        if len(raw_forbidden) > 0:
            raise HoloIntegrityError(
                f"Proof bundle contains forbidden axioms: {raw_forbidden}",
                rc=HFS5_TAMPER_DETECTED,
            )
    else:
        raise HoloIntegrityError(
            "Proof bundle lean_receipt missing forbidden_axioms audit field",
            rc=HFS5_TAMPER_DETECTED,
        )

    if lean_receipt.get("lean_executed") is not True:
        raise HoloIntegrityError(
            "Proof bundle failed Lean gate: lean_executed is not True",
            rc=HFS5_TAMPER_DETECTED,
        )
    if lean_receipt.get("ok") is not True:
        raise HoloIntegrityError(
            "Proof bundle failed Lean gate: lean_receipt.ok is not True",
            rc=HFS5_TAMPER_DETECTED,
        )

    rc_val = lean_receipt.get("returncode")
    if not _is_strict_int(rc_val) or rc_val != 0:
        raise HoloIntegrityError(
            f"Proof bundle failed Lean gate: returncode={rc_val!r} (expected 0)",
            rc=HFS5_TAMPER_DETECTED,
        )
    warn_val = lean_receipt.get("warning_count")
    if not _is_strict_int(warn_val) or warn_val != 0:
        raise HoloIntegrityError(
            f"Proof bundle failed Lean gate: warning_count={warn_val!r} (expected 0)",
            rc=HFS5_TAMPER_DETECTED,
        )

    for flag in (
        "zero_sorry",
        "zero_sorryAx",
        "zero_nonstandard_axioms",
        "zero_native_decide",
        "zero_bv_decide",
    ):
        if lean_receipt.get(flag) is not True:
            raise HoloIntegrityError(
                f"Proof bundle failed Lean gate: {flag} is not True",
                rc=HFS5_TAMPER_DETECTED,
            )

    raw_tc = lean_receipt.get("lean_toolchain")
    raw_ver = lean_receipt.get("lean_version")
    norm_tc = normalize_lean_toolchain(raw_tc) if raw_tc is not None else None
    norm_ver = normalize_lean_toolchain(raw_ver) if raw_ver is not None else None
    if norm_tc is None and norm_ver is None:
        raise HoloIntegrityError(
            f"Proof bundle failed Lean gate: invalid lean_toolchain={raw_tc!r}",
            rc=HFS5_TAMPER_DETECTED,
        )
    if norm_tc is not None and norm_ver is not None and norm_tc != norm_ver:
        raise HoloIntegrityError(
            f"Proof bundle failed Lean gate: lean_toolchain={norm_tc} != lean_version={norm_ver}",
            rc=HFS5_TAMPER_DETECTED,
        )
    eff_ver = norm_tc or norm_ver
    if expected_version and eff_ver != expected_version:
        raise HoloIntegrityError(
            f"Proof bundle failed Lean gate: Lean version {eff_ver!r} != pinned {expected_version!r}",
            rc=HFS5_TAMPER_DETECTED,
        )

    sha_a = lean_receipt.get("source_sha256")
    sha_b = lean_receipt.get("sha256")
    if sha_a is not None and sha_b is not None and sha_a != sha_b:
        raise HoloIntegrityError(
            "Proof bundle failed Lean gate: source_sha256 != sha256",
            rc=HFS5_TAMPER_DETECTED,
        )
    source_sha = sha_a if sha_a is not None else sha_b
    if not isinstance(source_sha, str) or not _SHA256_HEX_RE.fullmatch(source_sha):
        raise HoloIntegrityError(
            f"Proof bundle failed Lean gate: invalid source_sha256={source_sha!r}",
            rc=HFS5_TAMPER_DETECTED,
        )
    if expected_source_sha256 is not None and source_sha != expected_source_sha256:
        raise HoloIntegrityError(
            f"Proof bundle failed Lean gate: source_sha256 mismatch "
            f"(expected {expected_source_sha256[:16]}, got {source_sha[:16]})",
            rc=HFS5_TAMPER_DETECTED,
        )

    nt_a = lean_receipt.get("n_theorems")
    nt_b = lean_receipt.get("n_declared_theorems")
    if nt_a is not None and nt_b is not None and nt_a != nt_b:
        raise HoloIntegrityError(
            f"Proof bundle failed Lean gate: n_theorems={nt_a!r} != n_declared_theorems={nt_b!r}",
            rc=HFS5_TAMPER_DETECTED,
        )
    n_theorems = nt_a if nt_a is not None else nt_b
    if not _is_strict_int(n_theorems) or n_theorems < int(min_theorems):
        raise HoloIntegrityError(
            f"Proof bundle failed Lean gate: n_theorems={n_theorems!r} < required {min_theorems}",
            rc=HFS5_TAMPER_DETECTED,
        )
    n_reports = lean_receipt.get("n_axiom_reports")
    if not _is_strict_int(n_reports) or n_reports != n_theorems:
        raise HoloIntegrityError(
            f"Proof bundle failed Lean gate: n_axiom_reports={n_reports!r} != n_theorems={n_theorems!r}",
            rc=HFS5_TAMPER_DETECTED,
        )

    if "non_ascii_bytes" in lean_receipt:
        na = lean_receipt["non_ascii_bytes"]
        if not _is_strict_int(na) or na != 0:
            raise HoloIntegrityError(
                f"Proof bundle failed Lean gate: non_ascii_bytes={na!r} (expected 0)",
                rc=HFS5_TAMPER_DETECTED,
            )
    if "stderr_lines" in lean_receipt:
        se = lean_receipt["stderr_lines"]
        if not isinstance(se, list) or len(se) > 0:
            raise HoloIntegrityError(
                "Proof bundle failed Lean gate: non-empty stderr_lines",
                rc=HFS5_TAMPER_DETECTED,
            )
    if "forbidden_source_constructs" in lean_receipt:
        fc = lean_receipt["forbidden_source_constructs"]
        if not isinstance(fc, list) or len(fc) > 0:
            raise HoloIntegrityError(
                f"Proof bundle failed Lean gate: forbidden_source_constructs={fc!r}",
                rc=HFS5_TAMPER_DETECTED,
            )
    if "parse_errors" in lean_receipt:
        pe = lean_receipt["parse_errors"]
        if not isinstance(pe, list) or len(pe) > 0:
            raise HoloIntegrityError(
                f"Proof bundle failed Lean gate: parse_errors={pe!r}",
                rc=HFS5_TAMPER_DETECTED,
            )
    if "axioms_allowed" in lean_receipt:
        aa = lean_receipt["axioms_allowed"]
        if not isinstance(aa, list) or not set(str(x) for x in aa).issubset(ALLOWED_LEAN_AXIOMS):
            raise HoloIntegrityError(
                f"Proof bundle failed Lean gate: axioms_allowed={aa!r} outside standard axioms",
                rc=HFS5_TAMPER_DETECTED,
            )
    if "axiom_reports" in lean_receipt:
        ar = lean_receipt["axiom_reports"]
        if not isinstance(ar, list) or len(ar) != n_reports or not all(isinstance(x, str) for x in ar):
            raise HoloIntegrityError(
                "Proof bundle failed Lean gate: axiom_reports list malformed or count mismatch",
                rc=HFS5_TAMPER_DETECTED,
            )
        _recs, rep_names, rep_bad, rep_errs = parse_lean_axiom_output("\n".join(ar))
        if rep_bad:
            raise HoloIntegrityError(
                f"Proof bundle contains forbidden axioms: {rep_bad}",
                rc=HFS5_TAMPER_DETECTED,
            )
        if rep_errs or len(rep_names) != n_reports or len(set(rep_names)) != n_reports:
            raise HoloIntegrityError(
                f"Proof bundle failed Lean gate: invalid axiom_reports ({rep_errs[:1]})",
                rc=HFS5_TAMPER_DETECTED,
            )

    return {
        "lean_verified": True,
        "lean_executed": True,
        "lean_version": eff_ver,
        "lean_toolchain": str(raw_tc if raw_tc is not None else eff_ver),
        "source_sha256": source_sha,
        "n_theorems": n_theorems,
        "n_axiom_reports": n_reports,
        "forbidden_axioms": [],
    }


def validate_proof_bundle_dict(
    pb: Dict[str, Any],
    *,
    expected_bundle_sha256: Optional[str] = None,
    require_zero_forbidden_axioms: bool = True,
    require_controls_passed: bool = True,
    require_lean_verified: bool = True,
    expected_lean_version: str = PINNED_LEAN_VERSION,
    expected_lean_source_sha256: Optional[str] = None,
    min_lean_theorems: int = 1,
) -> Dict[str, Any]:
    """Fail-closed validation of a decoded `hfs5.proof_bundle.v1` dictionary."""
    if not isinstance(pb, dict) or pb.get("schema") != "hfs5.proof_bundle.v1":
        raise HoloIntegrityError(
            f"Unsupported or malformed proof bundle schema: {pb.get('schema') if isinstance(pb, dict) else type(pb).__name__}",
            rc=HFS5_TAMPER_DETECTED,
        )
    req_keys = (
        "schema",
        "proof_id",
        "claim",
        "replay_command",
        "lean_receipt",
        "forbidden_axioms",
        "negative_controls",
        "controls_all_passed",
        "extra_artifacts",
    )
    if any(k not in pb for k in req_keys):
        raise HoloIntegrityError(
            "Proof bundle missing required canonical fields",
            rc=HFS5_TAMPER_DETECTED,
        )
    core = {k: pb[k] for k in req_keys}
    recomputed = sha256_hex(canonical_json_bytes(core))
    if recomputed != pb.get("proof_bundle_sha256"):
        raise HoloIntegrityError(
            "Proof bundle SHA-256 does not match internal digest",
            rc=HFS5_TAMPER_DETECTED,
        )
    if expected_bundle_sha256 is not None and recomputed != expected_bundle_sha256:
        raise HoloIntegrityError(
            "Proof bundle SHA-256 does not match signed digest",
            rc=HFS5_TAMPER_DETECTED,
        )
    if require_zero_forbidden_axioms and len(pb.get("forbidden_axioms", [])) > 0:
        raise HoloIntegrityError(
            f"Proof bundle contains forbidden axioms: {pb['forbidden_axioms']}",
            rc=HFS5_TAMPER_DETECTED,
        )

    controls = pb.get("negative_controls")
    if not isinstance(controls, list):
        raise HoloIntegrityError(
            "Proof bundle negative_controls must be a list",
            rc=HFS5_TAMPER_DETECTED,
        )
    controls_recomputed = all(isinstance(c, dict) and c.get("passed") is True for c in controls) if controls else True
    if require_controls_passed and (pb.get("controls_all_passed") is not True or not controls_recomputed):
        raise HoloIntegrityError(
            "Proof bundle negative controls did not all pass",
            rc=HFS5_TAMPER_DETECTED,
        )

    lean_summary: Optional[Dict[str, Any]] = None
    if require_lean_verified:
        lean_summary = validate_lean_receipt(
            pb.get("lean_receipt"),
            expected_version=expected_lean_version,
            expected_source_sha256=expected_lean_source_sha256,
            min_theorems=min_lean_theorems,
        )
    else:
        try:
            lean_summary = validate_lean_receipt(
                pb.get("lean_receipt"),
                expected_version=expected_lean_version,
                expected_source_sha256=expected_lean_source_sha256,
                min_theorems=min_lean_theorems,
            )
        except HoloIntegrityError:
            lean_summary = None

    return {
        "proof_id": pb["proof_id"],
        "claim": pb["claim"],
        "proof_bundle_sha256": recomputed,
        "controls_all_passed": bool(pb["controls_all_passed"] and controls_recomputed),
        "n_negative_controls": len(controls),
        "forbidden_axioms": list(pb["forbidden_axioms"]),
        "lean_toolchain": (
            lean_summary["lean_toolchain"]
            if lean_summary is not None
            else (pb["lean_receipt"] or {}).get("lean_toolchain")
        ),
        "lean_version": lean_summary["lean_version"] if lean_summary is not None else None,
        "lean_executed": bool(lean_summary is not None and lean_summary["lean_executed"]),
        "lean_verified": bool(lean_summary is not None and lean_summary["lean_verified"]),
        "source_sha256": lean_summary["source_sha256"] if lean_summary is not None else None,
        "n_theorems": lean_summary["n_theorems"] if lean_summary is not None else 0,
        "n_axiom_reports": lean_summary["n_axiom_reports"] if lean_summary is not None else 0,
    }


def _import_ed25519():
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Ed25519 proof signing requires 'cryptography' (installed in repo .venv-linux)"
        ) from exc
    return Ed25519PrivateKey, Ed25519PublicKey, serialization, InvalidSignature


def generate_ed25519_keypair() -> Tuple[bytes, bytes]:
    """Generate a fresh Ed25519 (private_pem, public_pem) keypair."""
    Ed25519PrivateKey, _Ed25519PublicKey, serialization, _Inv = _import_ed25519()
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = pub.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return priv_pem, pub_pem


def attach_proof_bundle(
    drv: HoloDriveV5,
    proof_id: str,
    claim: str,
    lean_receipt: Optional[Dict[str, Any]] = None,
    negative_controls: Optional[Sequence[Dict[str, Any]]] = None,
    replay_command: str = "",
    extra_artifacts: Optional[Dict[str, str]] = None,
    *,
    require_lean_verified: bool = True,
    expected_lean_version: str = PINNED_LEAN_VERSION,
    min_lean_theorems: int = 1,
) -> Dict[str, Any]:
    """Attach a Merkle-sealed FormalGen/Lean + negative-control proof bundle into `drv`.

    Fail-closed by default (`require_lean_verified=True`): refuses to seal a proof bundle
    unless `lean_receipt` demonstrates live pinned Lean kernel execution with zero warnings
    and zero forbidden axioms.
    """
    if require_lean_verified:
        validate_lean_receipt(
            lean_receipt,
            expected_version=expected_lean_version,
            min_theorems=min_lean_theorems,
        )

    controls_list = [dict(c) for c in (negative_controls or [])]
    controls_all_passed = all(c.get("passed") is True for c in controls_list) if controls_list else True

    lean_clean: Optional[Dict[str, Any]] = None
    forbidden_axioms: List[str] = []
    if lean_receipt is not None:
        lean_clean = dict(lean_receipt)
        raw_fa = lean_clean.get("forbidden_axioms", [])
        forbidden_axioms = [str(x) for x in raw_fa] if isinstance(raw_fa, list) else [str(raw_fa)]

    core = {
        "schema": "hfs5.proof_bundle.v1",
        "proof_id": str(proof_id),
        "claim": str(claim),
        "replay_command": str(replay_command),
        "lean_receipt": lean_clean,
        "forbidden_axioms": forbidden_axioms,
        "negative_controls": controls_list,
        "controls_all_passed": bool(controls_all_passed),
        "extra_artifacts": {str(k): str(v) for k, v in sorted((extra_artifacts or {}).items())},
    }
    bundle_bytes = canonical_json_bytes(core)
    bundle_sha = sha256_hex(bundle_bytes)
    full = dict(core)
    full["proof_bundle_sha256"] = bundle_sha
    drv.put_slot(PROOF_SLOT_GROUP, "bundle_json", canonical_json_bytes(full), compress=True)
    return full


def _signing_payload_bytes(
    signer_id: str,
    target_generation: int,
    target_super_root_sha256: str,
    proof_bundle_sha256: str,
    note: str,
) -> bytes:
    return canonical_json_bytes({
        "schema": "hfs5.ed25519_sig_payload.v1",
        "signer_id": str(signer_id),
        "target_generation": int(target_generation),
        "target_super_root_sha256": str(target_super_root_sha256),
        "proof_bundle_sha256": str(proof_bundle_sha256),
        "note": str(note),
    })


def sign_holo_drive(
    holo_path: Path,
    private_key_pem: bytes,
    signer_id: str,
    note: str = "",
    *,
    require_valid_proof_bundle: bool = True,
) -> Dict[str, Any]:
    """Sign the current committed generation of `holo_path` with Ed25519 and append a signature commit.

    If the drive carries a proof bundle slot, `require_valid_proof_bundle=True` (default)
    refuses to sign unless the proof bundle passes fail-closed Lean + control validation.
    """
    Ed25519PrivateKey, _Ed25519PublicKey, serialization, _Inv = _import_ed25519()
    priv = serialization.load_pem_private_key(private_key_pem, password=None)
    if not isinstance(priv, Ed25519PrivateKey):
        raise ValueError("private_key_pem must be an Ed25519 private key")

    p = Path(holo_path).resolve()
    drv, info = HoloDriveV5.mount(p, full_audit=True)
    try:
        target_gen = int(info["generation"])
        target_sr = str(info["super_root_sha256"])
        pb_raw = drv.get_slot(PROOF_SLOT_GROUP, "bundle_json")
        pb_sha = ""
        if pb_raw is not None:
            pb = json.loads(pb_raw.decode("ascii"))
            if require_valid_proof_bundle:
                pb_checked = validate_proof_bundle_dict(pb)
                pb_sha = str(pb_checked["proof_bundle_sha256"])
            else:
                pb_sha = str(pb.get("proof_bundle_sha256", ""))

        payload = _signing_payload_bytes(signer_id, target_gen, target_sr, pb_sha, note)
        sig_bytes = priv.sign(payload)
        pub_pem = priv.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        sig_envelope = {
            "schema": "hfs5.ed25519_signature.v1",
            "signer_id": str(signer_id),
            "target_generation": target_gen,
            "target_super_root_sha256": target_sr,
            "proof_bundle_sha256": pb_sha,
            "note": str(note),
            "public_key_sha256": sha256_hex(pub_pem),
            "signature_b64": base64.b64encode(sig_bytes).decode("ascii"),
        }
        drv.put_slot(SIG_SLOT_GROUP, "ed25519_sig", canonical_json_bytes(sig_envelope), compress=True)
        cinfo = drv.commit(note=f"ed25519 sign gen {target_gen} by {signer_id}")
        return {
            "ok": True,
            "path": str(p),
            "signer_id": str(signer_id),
            "signed_target_generation": target_gen,
            "signed_target_super_root_sha256": target_sr,
            "signature_commit_generation": int(cinfo["generation"]),
            "signature_commit_super_root_sha256": cinfo["super_root_sha256"],
            "proof_bundle_sha256": pb_sha,
            "public_key_sha256": sig_envelope["public_key_sha256"],
        }
    finally:
        drv.close()


def verify_holo_proof_and_signature(
    holo_path: Path,
    public_key_pem: bytes,
    require_zero_forbidden_axioms: bool = True,
    require_controls_passed: bool = True,
    *,
    require_lean_verified: bool = True,
    require_proof_bundle: bool = False,
    expected_lean_version: str = PINNED_LEAN_VERSION,
    expected_lean_source_sha256: Optional[str] = None,
    min_lean_theorems: int = 1,
) -> Dict[str, Any]:
    """Fail-closed cryptographic verification of an Ed25519 signature + sealed proof bundle."""
    _Ed25519PrivateKey, Ed25519PublicKey, serialization, InvalidSignature = _import_ed25519()
    pub = serialization.load_pem_public_key(public_key_pem)
    if not isinstance(pub, Ed25519PublicKey):
        raise ValueError("public_key_pem must be an Ed25519 public key")

    p = Path(holo_path).resolve()
    drv, head_info = HoloDriveV5.mount(p, full_audit=True)
    try:
        sig_raw = drv.get_slot(SIG_SLOT_GROUP, "ed25519_sig")
        if sig_raw is None:
            raise HoloIntegrityError("Drive contains no Ed25519 signature envelope", rc=HFS5_TAMPER_DETECTED)
        env = json.loads(sig_raw.decode("ascii"))
        target_gen = int(env["target_generation"])
        target_sr = str(env["target_super_root_sha256"])
        pb_sha_signed = str(env.get("proof_bundle_sha256", ""))
        signer_id = str(env["signer_id"])
        note = str(env.get("note", ""))

        # 1. Fail closed if drive was modified AFTER the signature commit!
        if int(head_info["generation"]) != target_gen + 1:
            raise HoloIntegrityError(
                f"Unsigned post-signature commits detected: head_gen={head_info['generation']} "
                f"expected={target_gen + 1}",
                rc=HFS5_TAMPER_DETECTED,
            )
        if drv.parent_commit_id != target_sr:
            raise HoloIntegrityError(
                "Parent super_root_sha256 does not match signed target_super_root_sha256",
                rc=HFS5_TAMPER_DETECTED,
            )

        # 2. Verify Ed25519 cryptographic signature
        payload = _signing_payload_bytes(signer_id, target_gen, target_sr, pb_sha_signed, note)
        try:
            sig_bytes = base64.b64decode(env["signature_b64"].encode("ascii"), validate=True)
            pub.verify(sig_bytes, payload)
        except (InvalidSignature, ValueError) as exc:
            raise HoloIntegrityError("Ed25519 signature verification failed", rc=HFS5_TAMPER_DETECTED) from exc

        # 3. Verify that HEAD has no content changes outside the signature slot vs signed target gen
        head_tensors = {k: v.block_ref.sha256 for k, v in drv.tensors.items()}
        head_pages = [(pg.page_id, pg.text_ref.sha256, pg.phase_ref.sha256) for pg in drv.pages]
        head_geos = {k: v.block_ref.sha256 for k, v in drv.geometries.items()}
        head_edges = [e.to_manifest() for e in drv.edges]
        head_slots = {
            k: v.block_ref.sha256
            for k, v in drv.slots.items()
            if k != (SIG_SLOT_GROUP, "ed25519_sig")
        }
        head_episodes_sha = drv.episodes_ref.sha256 if drv.episodes_ref is not None else None
    finally:
        drv.close()

    # 4. Checkout exact signed target generation and verify super-root + content parity + proof bundle
    drv_t, tgt_info = HoloDriveV5.mount(p, full_audit=True, generation=target_gen)
    try:
        if tgt_info["super_root_sha256"] != target_sr:
            raise HoloIntegrityError(
                "Checked-out target generation super_root mismatch", rc=HFS5_TAMPER_DETECTED
            )
        tgt_tensors = {k: v.block_ref.sha256 for k, v in drv_t.tensors.items()}
        tgt_pages = [(pg.page_id, pg.text_ref.sha256, pg.phase_ref.sha256) for pg in drv_t.pages]
        tgt_geos = {k: v.block_ref.sha256 for k, v in drv_t.geometries.items()}
        tgt_edges = [e.to_manifest() for e in drv_t.edges]
        tgt_slots = {
            k: v.block_ref.sha256
            for k, v in drv_t.slots.items()
            if k != (SIG_SLOT_GROUP, "ed25519_sig")
        }
        tgt_episodes_sha = drv_t.episodes_ref.sha256 if drv_t.episodes_ref is not None else None
        if (
            head_tensors != tgt_tensors
            or head_pages != tgt_pages
            or head_geos != tgt_geos
            or head_edges != tgt_edges
            or head_slots != tgt_slots
            or head_episodes_sha != tgt_episodes_sha
        ):
            raise HoloIntegrityError(
                "Content mutated inside signature commit relative to signed target generation",
                rc=HFS5_TAMPER_DETECTED,
            )

        proof_summary: Optional[Dict[str, Any]] = None
        pb_raw = drv_t.get_slot(PROOF_SLOT_GROUP, "bundle_json")
        if pb_raw is not None:
            pb = json.loads(pb_raw.decode("ascii"))
            proof_summary = validate_proof_bundle_dict(
                pb,
                expected_bundle_sha256=pb_sha_signed,
                require_zero_forbidden_axioms=require_zero_forbidden_axioms,
                require_controls_passed=require_controls_passed,
                require_lean_verified=require_lean_verified,
                expected_lean_version=expected_lean_version,
                expected_lean_source_sha256=expected_lean_source_sha256,
                min_lean_theorems=min_lean_theorems,
            )
        elif pb_sha_signed:
            raise HoloIntegrityError(
                "Signature references proof_bundle_sha256 but proof slot is missing",
                rc=HFS5_TAMPER_DETECTED,
            )
        elif require_proof_bundle:
            raise HoloIntegrityError(
                "Drive contains no sealed proof bundle",
                rc=HFS5_TAMPER_DETECTED,
            )

        return {
            "ok": True,
            "signature_valid": True,
            "lean_verified": bool(proof_summary is not None and proof_summary.get("lean_verified") is True),
            "signer_id": signer_id,
            "signed_target_generation": target_gen,
            "signed_target_super_root_sha256": target_sr,
            "head_super_root_sha256": head_info["super_root_sha256"],
            "proof_bundle": proof_summary,
        }
    finally:
        drv_t.close()
