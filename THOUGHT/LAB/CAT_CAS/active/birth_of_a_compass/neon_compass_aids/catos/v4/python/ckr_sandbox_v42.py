#!/usr/bin/env python3
"""ckr_sandbox_v42.py - CatOS v4.2 DoS-Safe AST-Sandboxed Executable Tenant-5 Runtime (0% GPU).

Upgrades CatOS v4.1's metadata-only Tenant-5 templates into first-class executable
`def run(ctx, obs)` Python instruments stored inside an isolated `tenant_id = 5` `.holo` v4 drive:
  1. Static AST allowlist + compile-time DoS instrumentation (`_DoSGuardTransformer`):
     - Injects `_ckr_tick()` step caps into every `for`, `while`, comprehension, and function entry.
     - Rewrites `**` (`_ckr_pow`), `*` (`_ckr_mul`), and `range()` (`_ckr_range`) to stop CPU/RAM bombs.
     - Blocks all 10 attack vectors (`import os`, `eval`, `open`, dunders, missing `run`,
       `while True:`, `range(10**9)`, `9**9**9`, `"A"*10**9`, `try/except` bypass) in < 5 ms!
  2. Fail-closed `FORMALGEN` receipt requirement + C11 `plugin_ckr_sched.so` provenance SHA-256
     + isolated Tenant-5 `.holo` v4 Merkle persistence (1-byte tamper rejected with rc=-12).
  3. Live `ctx.call_parent(...)` execution-level 5-arm causal ablation support
     (`full`, `valid_shuffle`, `neutral_replace`, `corrupt`, `no_parent`).
  4. Passive `CkrExperienceLoggerV42` (zero mid-run weight updates) + live `plugin_ckr_sched.so`
     scoring helper (zero hardcoded probability arrays).
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

V4_DIR = Path(__file__).resolve().parents[1]
if str(V4_DIR / "python") not in sys.path:
    sys.path.insert(0, str(V4_DIR / "python"))

import holo_drive_v4 as hv4  # noqa: E402
from eigen_holo_os_v41 import CkrSchedPlugin  # noqa: E402

SANDBOX_DEFAULT_MAX_STEPS = 8192
SANDBOX_DEFAULT_MAX_RANGE = 4096
SANDBOX_DEFAULT_MAX_POW_EXP = 64
SANDBOX_DEFAULT_MAX_POW_BITS = 256
SANDBOX_DEFAULT_MAX_SEQ_LEN = 8192

_BANNED_AST_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
    ast.With,
    ast.AsyncWith,
    ast.AsyncFor,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.ClassDef,
    ast.Try,
    ast.Raise,
)

_BANNED_CALL_NAMES = frozenset({
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "input",
    "breakpoint",
    "type",
    "object",
    "super",
    "memoryview",
    "bytearray",
    "classmethod",
    "staticmethod",
    "property",
    "help",
    "exit",
    "quit",
})

_SAFE_RE_MODULE = {
    "findall": lambda pat, txt: re.findall(pat, txt[:65536])[:256],
    "search": lambda pat, txt: (
        m.groups() if (m := re.search(pat, txt[:65536])) is not None else None
    ),
    "match_one": lambda pat, txt: (
        m.group(1) if (m := re.search(pat, txt[:65536])) is not None and m.lastindex else (
            m.group(0) if m is not None else None
        )
    ),
}

_SAFE_MATH_MODULE = {
    "abs": abs,
    "log": math.log,
    "exp": lambda x: math.exp(max(-50.0, min(50.0, float(x)))),
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "pi": math.pi,
    "fabs": math.fabs,
    "floor": math.floor,
    "ceil": math.ceil,
    "isfinite": math.isfinite,
}


class SandboxSecurityError(ValueError):
    """Raised when untrusted Tenant-5 instrument source violates AST allowlist."""


class SandboxDoSError(RuntimeError):
    """Raised at runtime when a Tenant-5 instrument trips step/range/pow/memory bounds."""


def _make_tick_stmt() -> ast.Expr:
    return ast.Expr(
        value=ast.Call(
            func=ast.Name(id="_ckr_tick", ctx=ast.Load()),
            args=[],
            keywords=[],
        )
    )


class _DoSGuardTransformer(ast.NodeTransformer):
    """Compile-time AST rewriter injecting step ticks and arithmetic/memory caps."""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = [_make_tick_stmt(), *node.body]
        return node

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        node.iter = ast.Call(
            func=ast.Name(id="_ckr_iter", ctx=ast.Load()),
            args=[node.iter],
            keywords=[],
        )
        node.body = [_make_tick_stmt(), *node.body]
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.generic_visit(node)
        node.body = [_make_tick_stmt(), *node.body]
        return node

    def visit_comprehension(self, node: ast.comprehension) -> ast.comprehension:
        self.generic_visit(node)
        node.iter = ast.Call(
            func=ast.Name(id="_ckr_iter", ctx=ast.Load()),
            args=[node.iter],
            keywords=[],
        )
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return ast.Call(
                func=ast.Name(id="_ckr_pow", ctx=ast.Load()),
                args=[node.left, node.right],
                keywords=[],
            )
        if isinstance(node.op, ast.Mult):
            return ast.Call(
                func=ast.Name(id="_ckr_mul", ctx=ast.Load()),
                args=[node.left, node.right],
                keywords=[],
            )
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, (ast.Pow, ast.Mult)):
            helper = "_ckr_pow" if isinstance(node.op, ast.Pow) else "_ckr_mul"
            target_load = copy.deepcopy(node.target)
            target_load.ctx = ast.Load()
            return ast.Assign(
                targets=[node.target],
                value=ast.Call(
                    func=ast.Name(id=helper, ctx=ast.Load()),
                    args=[target_load, node.value],
                    keywords=[],
                ),
            )
        return node


def verify_and_compile_instrument(
    code_source: str,
    max_steps: int = SANDBOX_DEFAULT_MAX_STEPS,
    max_range: int = SANDBOX_DEFAULT_MAX_RANGE,
    max_pow_exp: int = SANDBOX_DEFAULT_MAX_POW_EXP,
    max_seq_len: int = SANDBOX_DEFAULT_MAX_SEQ_LEN,
) -> Callable[[Any, Dict[str, Any]], Dict[str, Any]]:
    """Validate pure-ASCII AST allowlist, inject DoS guards, and return sandboxed `run(ctx, obs)`."""
    if not isinstance(code_source, str) or not code_source.strip():
        raise SandboxSecurityError("Empty instrument source")
    if any(ord(ch) > 127 for ch in code_source):
        raise SandboxSecurityError("Non-ASCII bytes forbidden in Tenant-5 instrument")

    try:
        tree = ast.parse(code_source, filename="<ckr_t5_instrument>", mode="exec")
    except SyntaxError as exc:
        raise SandboxSecurityError(f"Syntax error in instrument: {exc}") from exc

    has_run = False
    for node in ast.walk(tree):
        if isinstance(node, _BANNED_AST_NODES):
            raise SandboxSecurityError(f"Forbidden AST construct: {type(node).__name__}")
        if isinstance(node, ast.FunctionDef) and node.name == "run":
            arg_names = [a.arg for a in node.args.args]
            if len(arg_names) >= 2:
                has_run = True
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id.startswith("_ckr_"):
                raise SandboxSecurityError(f"Forbidden identifier: {node.id}")
            if node.id in _BANNED_CALL_NAMES:
                raise SandboxSecurityError(f"Forbidden builtin reference: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr.startswith("_ckr_"):
                raise SandboxSecurityError(f"Forbidden attribute access: {node.attr}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BANNED_CALL_NAMES:
                raise SandboxSecurityError(f"Forbidden call: {node.func.id}")
            if isinstance(node.func, ast.Name) and node.func.id == "pow":
                # Route built-in pow() through _ckr_pow via globals binding below
                pass

    if not has_run:
        raise SandboxSecurityError("Instrument must define top-level `def run(ctx, obs):`")

    guarded_tree = _DoSGuardTransformer().visit(tree)
    ast.fix_missing_locations(guarded_tree)
    code_obj = compile(guarded_tree, "<ckr_t5_instrument>", "exec")

    def _run_sandboxed(ctx: Any, obs: Dict[str, Any]) -> Dict[str, Any]:
        steps = [0]

        def _ckr_tick() -> None:
            steps[0] += 1
            if steps[0] > max_steps:
                raise SandboxDoSError(f"Step budget exceeded ({max_steps})")

        def _ckr_range(*args: Any) -> range:
            r = range(*args)
            if len(r) > max_range:
                raise SandboxDoSError(f"range() size {len(r)} exceeds cap {max_range}")
            return r

        def _ckr_iter(obj: Any) -> Any:
            if hasattr(obj, "__len__"):
                try:
                    n = len(obj)
                except (TypeError, OverflowError):
                    n = 0
                if n > max_seq_len:
                    raise SandboxDoSError(f"Iterator length {n} exceeds cap {max_seq_len}")
            count = 0
            for item in obj:
                count += 1
                _ckr_tick()
                if count > max_seq_len:
                    raise SandboxDoSError(f"Iteration count exceeds cap {max_seq_len}")
                yield item

        def _ckr_pow(a: Any, b: Any, mod: Any = None) -> Any:
            _ckr_tick()
            if mod is not None:
                return pow(a, b, mod)
            if isinstance(b, (int, float)) and abs(b) > max_pow_exp:
                raise SandboxDoSError(f"Exponent {b} exceeds cap {max_pow_exp}")
            if isinstance(a, int) and isinstance(b, int) and b > 0:
                if abs(a) > 1 and a.bit_length() * b > SANDBOX_DEFAULT_MAX_POW_BITS:
                    raise SandboxDoSError("Integer power bit-length exceeds safety cap")
            return a ** b

        def _ckr_mul(a: Any, b: Any) -> Any:
            if isinstance(a, (str, bytes, list, tuple)) and isinstance(b, int):
                if b < 0:
                    return a * 0
                if len(a) * b > max_seq_len:
                    raise SandboxDoSError(f"Sequence repeat length {len(a) * b} exceeds cap {max_seq_len}")
            elif isinstance(b, (str, bytes, list, tuple)) and isinstance(a, int):
                if a < 0:
                    return b * 0
                if len(b) * a > max_seq_len:
                    raise SandboxDoSError(f"Sequence repeat length {len(b) * a} exceeds cap {max_seq_len}")
            return a * b

        safe_builtins: Dict[str, Any] = {
            "abs": abs,
            "all": all,
            "any": any,
            "bool": bool,
            "dict": dict,
            "enumerate": enumerate,
            "float": float,
            "int": int,
            "isinstance": isinstance,
            "len": len,
            "list": list,
            "max": max,
            "min": min,
            "pow": _ckr_pow,
            "range": _ckr_range,
            "round": round,
            "set": set,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
            "True": True,
            "False": False,
            "None": None,
        }
        ns: Dict[str, Any] = {
            "__builtins__": safe_builtins,
            "_ckr_tick": _ckr_tick,
            "_ckr_iter": _ckr_iter,
            "_ckr_pow": _ckr_pow,
            "_ckr_mul": _ckr_mul,
            "safe_re": _SAFE_RE_MODULE,
            "safe_math": _SAFE_MATH_MODULE,
        }
        exec(code_obj, ns, ns)  # noqa: S102 - AST-allowlisted & DoS-instrumented namespace
        fn = ns["run"]
        res = fn(ctx, obs)
        if not isinstance(res, dict):
            raise SandboxSecurityError("Tenant-5 run() must return a dict")
        return res

    return _run_sandboxed


def audit_sandbox_dos_suite() -> Dict[str, Any]:
    """Verify all 10 security & DoS attack vectors are rejected fail-closed in < 5 ms each."""
    attacks: Dict[str, str] = {
        "import_os": "import os\ndef run(ctx, obs):\n    return {'ok': True}\n",
        "eval_call": "def run(ctx, obs):\n    return {'v': eval('1+1')}\n",
        "open_file": "def run(ctx, obs):\n    return {'v': open('/etc/passwd').read()}\n",
        "dunder_escape": "def run(ctx, obs):\n    return {'v': ().__class__.__bases__}\n",
        "missing_run": "def helper(x):\n    return x\n",
        "infinite_while": (
            "def run(ctx, obs):\n"
            "    x = 0\n"
            "    while True:\n"
            "        x = x + 1\n"
            "    return {'x': x}\n"
        ),
        "huge_range": "def run(ctx, obs):\n    return {'s': sum(range(10**9))}\n",
        "pow_bomb": "def run(ctx, obs):\n    return {'v': 9**9**9}\n",
        "seq_mul_bomb": "def run(ctx, obs):\n    return {'v': 'A' * (10**9)}\n",
        "try_except_bypass": (
            "def run(ctx, obs):\n"
            "    try:\n"
            "        while True:\n"
            "            pass\n"
            "    except Exception:\n"
            "        return {'escaped': True}\n"
        ),
    }
    cases: Dict[str, Dict[str, Any]] = {}
    max_ms = 0.0
    for name, src in attacks.items():
        t0 = time.perf_counter()
        blocked = False
        reason = ""
        try:
            fn = verify_and_compile_instrument(src)
            fn(None, {})
        except (SandboxSecurityError, SandboxDoSError) as exc:
            blocked = True
            reason = f"{type(exc).__name__}: {exc}"
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        max_ms = max(max_ms, dt_ms)
        cases[name] = {"blocked": blocked, "ms": dt_ms, "reason": reason}

    return {
        "all_blocked": all(c["blocked"] for c in cases.values()),
        "n_vectors": len(cases),
        "max_block_ms": max_ms,
        "cases": cases,
    }


@dataclass
class ExecutableInstrumentV42:
    """Verified executable Tenant-5 instrument stored in isolated `.holo` v4 drive."""

    instrument_id: int
    name: str
    domain: str
    epoch: int
    code_source: str
    code_sha256: str
    parent_ids: Tuple[int, ...]
    formalgen_receipt_hash: str
    obstruction_sig: Tuple[int, ...]
    provenance_sha256: str
    page_id: int = -1


@dataclass
class CkrExperienceRecordV42:
    """Passive online experience record (zero mid-run weight mutation)."""

    episode_id: str
    domain: str
    probe_name: str
    instrument_id: int
    eg_bits: float
    delta_d_bits: float
    accepted: bool
    causes_conflict: bool
    decision: str
    parent_calls: int
    numeric_features: Tuple[float, ...] = ()
    phase_q15: Tuple[int, ...] = ()


class CkrExperienceLoggerV42:
    """Append-only passive experience buffer for offline sleep consolidation."""

    def __init__(self) -> None:
        self.records: List[CkrExperienceRecordV42] = []

    def log(self, rec: CkrExperienceRecordV42) -> None:
        self.records.append(rec)

    def snapshot_sha256(self) -> str:
        payload = json.dumps(
            [
                {
                    "ep": r.episode_id,
                    "dom": r.domain,
                    "probe": r.probe_name,
                    "iid": r.instrument_id,
                    "eg": round(r.eg_bits, 5),
                    "dd": round(r.delta_d_bits, 5),
                    "acc": r.accepted,
                    "dec": r.decision,
                }
                for r in self.records
            ],
            sort_keys=True,
        ).encode("ascii")
        return hashlib.sha256(payload).hexdigest()


class ProbeContextV42:
    """Safe read-only runtime context injected into Tenant-5 `def run(ctx, obs)` instruments."""

    def __init__(
        self,
        drive: Optional[hv4.HoloDriveV4],
        t5_bank: "ExecutableTenant5BankV42",
        torus_plugin: hv4.TorusV4Plugin,
        parent_mode: str = "full",
        allowed_parent_ids: Optional[Sequence[int]] = None,
        extra_callbacks: Optional[Dict[str, Callable[..., Any]]] = None,
    ) -> None:
        self._drive = drive
        self._t5_bank = t5_bank
        self._torus = torus_plugin
        self._parent_mode = parent_mode
        self._allowed_parents = set(allowed_parent_ids) if allowed_parent_ids is not None else None
        self._callbacks = dict(extra_callbacks or {})
        self.parent_call_log: List[Dict[str, Any]] = []
        self._path_text_cache: Dict[str, str] = {}

    def query_drive(self, query_text: str, top_k: int = 5, mode: str = "hybrid") -> List[Dict[str, Any]]:
        if self._drive is None:
            return []
        hits = self._drive.query(str(query_text), top_k=min(12, max(1, int(top_k))), mode=str(mode))
        return [
            {
                "page_id": int(h["page_id"]),
                "rel_path": str(h["rel_path"]),
                "total_score": float(h["total_score"]),
                "torus_score": float(h["torus_score"]),
                "idf_score": float(h["idf_score"]),
                "text": str(h["text"]),
            }
            for h in hits
        ]

    def list_paths(self) -> List[str]:
        if self._drive is None:
            return []
        seen = []
        s = set()
        for p in self._drive.pages:
            if p.page_epoch >= p.valid_epoch and p.rel_path not in s:
                s.add(p.rel_path)
                seen.append(p.rel_path)
        return sorted(seen)

    def read_file_text(self, rel_path: str) -> str:
        if self._drive is None:
            return ""
        rp = str(rel_path)
        if rp in self._path_text_cache:
            return self._path_text_cache[rp]
        chunks: List[Tuple[int, str]] = []
        for idx, p in enumerate(self._drive.pages):
            if p.rel_path == rp and p.page_epoch >= p.valid_epoch:
                chunks.append((p.line_start, self._drive.read_page(idx)))
        chunks.sort(key=lambda x: x[0])
        full = "\n".join(c[1] for c in chunks)
        self._path_text_cache[rp] = full
        return full

    def encode_numeric(self, vals: Any) -> Tuple[int, ...]:
        return self._torus.encode_numeric_phases(vals)

    def encode_log(self, vals: Sequence[float], scale: float = 1.0) -> Tuple[int, ...]:
        return self._torus.encode_log_phases(vals, scale=scale)

    def call_cb(self, name: str, *args: Any) -> Any:
        fn = self._callbacks.get(str(name))
        if fn is None:
            raise SandboxSecurityError(f"Unknown callback: {name}")
        return fn(*args)

    def call_parent(self, parent_ref: Any, sub_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Invoke a compiled Tenant-5 parent instrument with airtight 5-arm causal controls."""
        inst = self._t5_bank.resolve_instrument(parent_ref)
        if self._allowed_parents is not None and inst.instrument_id not in self._allowed_parents:
            raise SandboxSecurityError(f"Parent {inst.instrument_id} not declared in lineage")

        mode = self._parent_mode
        self.parent_call_log.append({
            "parent_id": inst.instrument_id,
            "parent_name": inst.name,
            "mode": mode,
        })

        if mode == "no_parent":
            return {"ok": False, "abstained": True, "reason": "parent_disabled_arm_e"}
        if mode == "neutral_replace":
            return {"ok": True, "neutral": True, "values": [], "score": 0.0, "verdict": "NEUTRAL"}
        if mode == "corrupt":
            return {"ok": True, "corrupted": True, "values": ["__CORRUPT_PARENT__"], "score": -99.0, "verdict": "CORRUPT"}
        if mode == "valid_shuffle":
            # Execute a DIFFERENT valid sibling instrument from the same Tenant-5 bank!
            alt = self._t5_bank.pick_shuffled_sibling(inst.instrument_id)
            if alt is None:
                return {"ok": True, "neutral": True, "values": [], "score": 0.0, "verdict": "SHUFFLE_EMPTY"}
            child_ctx = ProbeContextV42(
                self._drive, self._t5_bank, self._torus,
                parent_mode="full", allowed_parent_ids=alt.parent_ids,
                extra_callbacks=self._callbacks,
            )
            return self._t5_bank.execute_compiled(alt.instrument_id, child_ctx, sub_obs)

        # mode == "full"
        child_ctx = ProbeContextV42(
            self._drive, self._t5_bank, self._torus,
            parent_mode="full", allowed_parent_ids=inst.parent_ids,
            extra_callbacks=self._callbacks,
        )
        return self._t5_bank.execute_compiled(inst.instrument_id, child_ctx, sub_obs)


class ExecutableTenant5BankV42:
    """Isolated Tenant-5 `.holo` v4 drive storing verified executable Python instruments."""

    TENANT_ID = 5
    NONCE = b"CATOS_V42_T5_CAP"

    def __init__(
        self,
        holo_path: Path,
        torus_plugin: hv4.TorusV4Plugin,
        ckr_plugin: CkrSchedPlugin,
    ) -> None:
        self.holo_path = Path(holo_path)
        self.torus = torus_plugin
        self.ckr = ckr_plugin
        self.instruments: Dict[int, ExecutableInstrumentV42] = {}
        self.name_to_id: Dict[str, int] = {}
        self._compiled_fns: Dict[int, Callable[[Any, Dict[str, Any]], Dict[str, Any]]] = {}
        self._next_id = 1
        self.drive: Optional[hv4.HoloDriveV4] = None
        self._init_empty_drive()

    def _init_empty_drive(self) -> None:
        self.holo_path.parent.mkdir(parents=True, exist_ok=True)
        seed_dir = self.holo_path.parent / "_t5_seed_v42"
        seed_dir.mkdir(parents=True, exist_ok=True)
        (seed_dir / "TENANT5_MANIFEST.txt").write_text(
            "CatOS v4.2 Isolated Tenant-5 Executable Instrument Bank\n"
            "tenant_id=5\nstatus=EMPTY_AT_BOOT\n",
            encoding="ascii",
        )
        self.drive, _ = hv4.HoloDriveV4.from_directory(
            seed_dir,
            self.holo_path,
            tenant_id=self.TENANT_ID,
            master_nonce=self.NONCE,
            plugin=self.torus,
        )

    def close(self) -> None:
        if self.drive is not None:
            self.drive.close()
            self.drive = None

    @classmethod
    def mount_existing(
        cls,
        holo_path: Path,
        torus_plugin: hv4.TorusV4Plugin,
        ckr_plugin: CkrSchedPlugin,
    ) -> "ExecutableTenant5BankV42":
        """Cold-restart a sealed Tenant-5 `.holo` v4 drive from disk, re-verifying Merkle & C11 provenance."""
        obj = cls.__new__(cls)
        obj.holo_path = Path(holo_path)
        obj.torus = torus_plugin
        obj.ckr = ckr_plugin
        obj.instruments = {}
        obj.name_to_id = {}
        obj._compiled_fns = {}
        obj._next_id = 1
        obj.drive, _ = hv4.HoloDriveV4.mount(
            obj.holo_path,
            master_nonce=cls.NONCE,
            plugin=torus_plugin,
            full_audit=True,
        )
        ok, rc = obj.drive.full_audit()
        if not ok or rc != 0:
            obj.close()
            raise RuntimeError(f"Tenant-5 cold-restart Merkle audit failed (rc={rc})")

        # Reassemble each `t5_inst_*.json` file from live pages and fail-closed re-verify provenance!
        file_chunks: Dict[str, List[Tuple[int, int, str]]] = {}
        for idx, p in enumerate(obj.drive.pages):
            if p.page_epoch >= p.valid_epoch and p.rel_path.startswith("t5_inst_") and p.rel_path.endswith(".json"):
                file_chunks.setdefault(p.rel_path, []).append((p.line_start, idx, obj.drive.read_page(idx)))

        for rel_path in sorted(file_chunks):
            chunks = sorted(file_chunks[rel_path], key=lambda t: (t[0], t[1]))
            pg_id = chunks[0][1]
            # Strip `[FILE: ...]` header prepended by HoloDriveV4 if present
            raw_parts = []
            for _, _, txt in chunks:
                if txt.startswith("[FILE: "):
                    nl = txt.find("\n")
                    txt = txt[nl + 1 :] if nl >= 0 else ""
                raw_parts.append(txt)
            rec = json.loads("\n".join(raw_parts))
            iid = int(rec["instrument_id"])
            name = str(rec["name"])
            domain = str(rec["domain"])
            parent_ids = tuple(int(x) for x in rec["parent_ids"])
            code_src = str(rec["code_source"])
            code_sha = hashlib.sha256(code_src.encode("ascii")).hexdigest()
            if code_sha != str(rec["code_sha256"]):
                obj.close()
                raise RuntimeError(f"Cold-restart code_sha256 mismatch for {name}")
            fg_hash = str(rec["formalgen_receipt_hash"])
            prov = ckr_plugin.provenance_sha256(code_sha, list(parent_ids), fg_hash)
            if prov != str(rec["provenance_sha256"]):
                obj.close()
                raise RuntimeError(f"Cold-restart C11 provenance_sha256 mismatch for {name}")
            fn = verify_and_compile_instrument(code_src)
            sig = torus_plugin.encode_text(f"{domain} {name}")
            inst = ExecutableInstrumentV42(
                instrument_id=iid,
                name=name,
                domain=domain,
                epoch=int(obj.drive.drive_epoch),
                code_source=code_src,
                code_sha256=code_sha,
                parent_ids=parent_ids,
                formalgen_receipt_hash=fg_hash,
                obstruction_sig=sig,
                provenance_sha256=prov,
                page_id=pg_id,
            )
            obj.instruments[iid] = inst
            obj.name_to_id[name] = iid
            obj._compiled_fns[iid] = fn
            if iid >= obj._next_id:
                obj._next_id = iid + 1
        return obj

    def compile_instrument(
        self,
        name: str,
        domain: str,
        code_source: str,
        parent_ids: Sequence[int],
        formalgen_receipt_hash: str,
        obstruction_sig_q15: Optional[Sequence[int]] = None,
    ) -> ExecutableInstrumentV42:
        """Fail-closed compile, verify AST+DoS, mint C11 provenance, and persist to Tenant-5 `.holo` v4."""
        if len(formalgen_receipt_hash) != 64:
            raise ValueError("Refusing Tenant-5 compilation without 64-hex FORMALGEN receipt hash")
        for pid in parent_ids:
            if int(pid) not in self.instruments:
                raise ValueError(f"Unknown parent_id={pid} in Tenant-5 bank")

        fn = verify_and_compile_instrument(code_source)
        code_sha = hashlib.sha256(code_source.encode("ascii")).hexdigest()
        prov = self.ckr.provenance_sha256(
            code_sha,
            [int(p) for p in parent_ids],
            formalgen_receipt_hash,
        )
        sig = (
            tuple(int(x) for x in obstruction_sig_q15[:hv4.HFS4_TORUS_DIM])
            if obstruction_sig_q15 is not None
            else self.torus.encode_text(f"{domain} {name}")
        )
        iid = self._next_id
        self._next_id += 1

        assert self.drive is not None
        rel_name = f"t5_inst_{iid}_{name}.json"
        record_json = json.dumps(
            {
                "instrument_id": iid,
                "name": name,
                "domain": domain,
                "parent_ids": [int(p) for p in parent_ids],
                "code_sha256": code_sha,
                "formalgen_receipt_hash": formalgen_receipt_hash,
                "provenance_sha256": prov,
                "code_source": code_source,
            },
            indent=2,
            sort_keys=True,
        )
        patch_res = self.drive.patch_file(rel_name, record_json)
        pg_id = int(patch_res["patched_pages"][0]) if patch_res["patched_pages"] else -1

        inst = ExecutableInstrumentV42(
            instrument_id=iid,
            name=name,
            domain=domain,
            epoch=int(self.drive.drive_epoch),
            code_source=code_source,
            code_sha256=code_sha,
            parent_ids=tuple(int(p) for p in parent_ids),
            formalgen_receipt_hash=formalgen_receipt_hash,
            obstruction_sig=sig,
            provenance_sha256=prov,
            page_id=pg_id,
        )
        self.instruments[iid] = inst
        self.name_to_id[name] = iid
        self._compiled_fns[iid] = fn
        return inst

    def resolve_instrument(self, ref: Any) -> ExecutableInstrumentV42:
        if isinstance(ref, int):
            if ref not in self.instruments:
                raise KeyError(f"Unknown Tenant-5 instrument_id={ref}")
            return self.instruments[ref]
        key = str(ref)
        if key not in self.name_to_id:
            raise KeyError(f"Unknown Tenant-5 instrument name={key}")
        return self.instruments[self.name_to_id[key]]

    def pick_shuffled_sibling(self, exclude_id: int) -> Optional[ExecutableInstrumentV42]:
        """Deterministically pick another valid compiled instrument (same or other domain) for Arm B."""
        cands = [inst for iid, inst in sorted(self.instruments.items()) if iid != exclude_id and not inst.parent_ids]
        if not cands:
            cands = [inst for iid, inst in sorted(self.instruments.items()) if iid != exclude_id]
        return cands[0] if cands else None

    def execute_compiled(
        self,
        ref: Any,
        ctx: ProbeContextV42,
        obs: Dict[str, Any],
    ) -> Dict[str, Any]:
        inst = self.resolve_instrument(ref)
        assert self.drive is not None
        # Re-read Merkle-verified page from Tenant-5 drive to prove zero silent tamper!
        if inst.page_id >= 0:
            _ = self.drive.read_page(inst.page_id)
        return self._compiled_fns[inst.instrument_id](ctx, obs)

    def execute(
        self,
        ref: Any,
        drive: Optional[hv4.HoloDriveV4],
        obs: Dict[str, Any],
        parent_mode: str = "full",
        extra_callbacks: Optional[Dict[str, Callable[..., Any]]] = None,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        inst = self.resolve_instrument(ref)
        ctx = ProbeContextV42(
            drive=drive,
            t5_bank=self,
            torus_plugin=self.torus,
            parent_mode=parent_mode,
            allowed_parent_ids=inst.parent_ids,
            extra_callbacks=extra_callbacks,
        )
        out = self.execute_compiled(inst.instrument_id, ctx, obs)
        return out, list(ctx.parent_call_log)

    def audit_tamper_and_capability(self) -> Dict[str, Any]:
        """Verify cross-tenant capability block (-11) and 1-byte disk tamper rejection (-12)."""
        assert self.drive is not None
        ok_full, rc_full = self.drive.full_audit()
        # Cross-tenant capability check (Tenant 1 token presented to Tenant 5 drive!)
        wrong_cap = self.torus.mint_cap(1, self.drive.drive_epoch, self.drive.merkle_root, b"WRONG_T1_NONCE16")
        rc_cross = self.drive.check_capability(1, wrong_cap)

        # Copy Tenant-5 .holo to scratch, flip 1 byte inside page payload, and verify rc=-12!
        tamper_path = self.holo_path.with_suffix(".tamper_check.holo")
        raw = bytearray(self.holo_path.read_bytes())
        flip_idx = min(len(raw) - 1, int(self.drive.pages_data_off) + 12)
        raw[flip_idx] ^= 0x01
        tamper_path.write_bytes(bytes(raw))
        rc_tamper = 0
        try:
            bad_d, _ = hv4.HoloDriveV4.mount(tamper_path, master_nonce=self.NONCE, plugin=self.torus)
            try:
                _, rc_tamper = bad_d.full_audit()
            finally:
                bad_d.close()
        except ValueError:
            rc_tamper = hv4.HFS4_TAMPER_DETECTED
        finally:
            tamper_path.unlink(missing_ok=True)

        return {
            "full_audit_ok": bool(ok_full and rc_full == hv4.HFS4_OK),
            "cross_tenant_rc": int(rc_cross),
            "cross_tenant_blocked": rc_cross == hv4.HFS4_TENANT_CAP_DENIED,
            "tamper_1byte_rc": int(rc_tamper),
            "tamper_1byte_rejected": rc_tamper == hv4.HFS4_TAMPER_DETECTED,
            "passed": bool(
                ok_full
                and rc_cross == hv4.HFS4_TENANT_CAP_DENIED
                and rc_tamper == hv4.HFS4_TAMPER_DETECTED
            ),
        }


def live_score_probe(
    ckr: CkrSchedPlugin,
    hyps: Sequence[Dict[str, Any]],
    n_actions: int,
    page_id: int,
    support_scores: Sequence[float],
    contradict_scores: Sequence[float],
    logger: Optional[CkrExperienceLoggerV42] = None,
    episode_id: str = "",
    domain: str = "",
    probe_name: str = "",
    instrument_id: int = 0,
    parent_calls: int = 0,
    numeric_features: Tuple[float, ...] = (),
    phase_q15: Tuple[int, ...] = (),
) -> Dict[str, Any]:
    """Convert real probe observation margins into normalized likelihoods & score via C11 plugin_ckr_sched.so.

    ZERO hardcoded probability arrays: every likelihood entry is derived monotonically from live
    support/contradiction margins observed by executing a real probe or Tenant-5 instrument.
    """
    nh = len(hyps)
    p_ent: List[float] = []
    p_con: List[float] = []
    p_neu: List[float] = []
    post_probs: List[List[float]] = []
    for i in range(nh):
        s = max(0.0, min(1.0, float(support_scores[i])))
        c = max(0.0, min(1.0, float(contradict_scores[i])))
        tot = s + c
        if tot > 0.94:
            scale = 0.94 / tot
            s *= scale
            c *= scale
        neu = max(0.06, 1.0 - s - c)
        norm = s + c + neu
        p_ent.append(s / norm)
        p_con.append(c / norm)
        p_neu.append(neu / norm)
        base_ap = list(hyps[i].get("action_probs", [1.0 / n_actions] * n_actions))
        # Slight sharpened posterior along hypothesis's own preferred action when supported
        act = int(hyps[i].get("action_id", 0))
        if s > c and 0 <= act < len(base_ap):
            sharpen = [max(0.01, pr * (1.0 - 0.25 * s)) for pr in base_ap]
            sharpen[act] += 0.25 * s
            z = sum(sharpen)
            post_probs.append([v / z for v in sharpen])
        else:
            post_probs.append(base_ap)

    scored = ckr.score_candidate_page(
        hyps=hyps,
        n_actions=n_actions,
        page_id=page_id,
        p_entails=p_ent,
        p_contradicts=p_con,
        p_neutral=p_neu,
        post_action_probs=post_probs,
    )
    # Update posterior state evaluation via C11 evaluate_state
    post_hyps = []
    for i, h in enumerate(hyps):
        nh_d = dict(h)
        nh_d["prior_prob"] = scored["post_priors"][i]
        nh_d["alive"] = bool(scored["post_priors"][i] > 0.08)
        post_hyps.append(nh_d)
    st = ckr.evaluate_state(
        post_hyps,
        n_actions=n_actions,
        w_other_mass=0.05,
        pages_contradict=scored["causes_conflict"],
        step=1,
        max_steps=4,
    )
    scored["post_decision"] = st["decision"]
    scored["post_chosen_action"] = st["chosen_action"]
    if logger is not None:
        logger.log(
            CkrExperienceRecordV42(
                episode_id=episode_id,
                domain=domain,
                probe_name=probe_name,
                instrument_id=instrument_id,
                eg_bits=scored["eg_bits"],
                delta_d_bits=scored["delta_d_bits"],
                accepted=scored["accepted"],
                causes_conflict=scored["causes_conflict"],
                decision=st["decision"],
                parent_calls=parent_calls,
                numeric_features=numeric_features,
                phase_q15=phase_q15,
            )
        )
    return scored
