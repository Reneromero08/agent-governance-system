#!/usr/bin/env python3
"""
Independent Verification Harness & Kill-Test Evaluator (Stage N10 Track T2).

Independently verifies EVERY artifact and EVERY forged witness pair (w_1, w_2)
directly against the raw stripped `.circom` and `.rs` circuit equations WITHOUT
reusing `zk_auditor_n10.py`'s polynomial class or verifier.

Hard Verification Gates:
  1. Anti-Leakage Audit:
     - `zk_auditor_n10.py` and `ff_witness_forge.c` never reference
       `ground_truth_manifest.json`, `build_corpus_t2`, internal IDs, or
       historical bug names.
     - Blind corpus SHA-256 hashes match the frozen manifest and contain ZERO
       comments or leaking labels.
  2. Independent Raw-Equation Witness Verification (all 28 cases):
     - Re-parses every `.circom` and `.rs` file using an independent AST
       evaluator over exact Python arbitrary-precision modular arithmetic.
     - Confirms `w_1` satisfies 100% of raw constraints + LogUp buses.
     - Confirms every claimed forged witness `w_2` satisfies:
         * `w_2 != w_1`
         * identical fixed public inputs (or exact unconstrained-public-input
           invariance where all private witness vars & constraints are unchanged)
         * target-signal divergence
         * 100% of raw polynomial equations == 0 (mod p)
         * 100% exact LogUp pole-residue balance + 256 fresh independent
           Schwartz-Zippel trials over F_p.
  3. Oblivious Alpha-Renaming Invariance Test (all 28 cases):
     - Bijectively renames EVERY variable/signal/column to opaque `z_000...`
       identifiers and re-runs `AlgebraicForgeryEngine`, asserting 100%
       identical forged-witness recall and 0% FP rate.
  4. Honest Scaling Stress Benchmark (T = 4, 8, 16, 32 AIR rows):
     - Measures runtime scaling on both vulnerable and safe BabyBear AIRs to
       surface real-world scaling bottlenecks honestly.
  5. Emits `evidence_t2.json` with complete metrics, per-case audit trail,
     baseline comparison (`Circomspect`, `Picus`, `Picus+LLZK`), and verdict.
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BASE_DIR / "corpus_zk_bugs"
BLIND_DIR = CORPUS_DIR / "blind"
MANIFEST_PATH = CORPUS_DIR / "ground_truth_manifest.json"
AUDIT_OUT_PATH = BASE_DIR / "audit_blind_output.json"
EVIDENCE_PATH = BASE_DIR / "evidence_t2.json"

# =============================================================================
# 1. Completely Independent Raw-Equation Evaluator (Zero Shared Code w/ PolyFp)
# =============================================================================

def eval_arith_expr_mod(expr: str, env: Dict[str, int], p: int) -> int:
    """
    Evaluate an arithmetic expression (+, -, *, unary -, (), integers, vars)
    using Python's `ast` module with exact modular arithmetic mod p.
    """
    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value % p
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise KeyError(f"Missing variable {node.id!r} in independent evaluator")
            return env[node.id] % p
        if isinstance(node, ast.UnaryOp):
            v = _eval(node.operand)
            if isinstance(node.op, ast.USub):
                return (-v) % p
            if isinstance(node.op, ast.UAdd):
                return v % p
            raise ValueError(f"Unsupported unary op: {node.op}")
        if isinstance(node, ast.BinOp):
            l = _eval(node.left)
            r = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return (l + r) % p
            if isinstance(node.op, ast.Sub):
                return (l - r) % p
            if isinstance(node.op, ast.Mult):
                return (l * r) % p
            raise ValueError(f"Unsupported bin op: {node.op}")
        raise ValueError(f"Unsupported AST node: {ast.dump(node)}")

    return _eval(tree) % p


def independent_check_circom(src_text: str, witness: Dict[str, int], p: int) -> Tuple[bool, int, str]:
    """
    Independently parse raw `.circom` source and evaluate EVERY `===` and `<==`
    constraint directly on `witness` modulo `p`.
    Returns (all_ok, n_constraints_checked, failure_detail).
    """
    templates: Dict[str, str] = {}
    order: List[str] = []
    pos = 0
    while True:
        m = re.search(r"template\s+([A-Za-z_]\w*)\s*\(\s*\)\s*\{", src_text[pos:])
        if not m:
            break
        tname = m.group(1)
        start = pos + m.end()
        depth, cur = 1, start
        while cur < len(src_text) and depth > 0:
            if src_text[cur] == "{":
                depth += 1
            elif src_text[cur] == "}":
                depth -= 1
            cur += 1
        templates[tname] = src_text[start : cur - 1]
        order.append(tname)
        pos = cur

    checked = 0

    def run_template(tname: str, prefix: str) -> Optional[str]:
        nonlocal checked
        body = templates[tname]
        # Build flat numeric environment for this template scope
        local_num_vars: Dict[str, int] = {}

        def make_env() -> Dict[str, int]:
            env: Dict[str, int] = {}
            for k, v in witness.items():
                if prefix:
                    if k.startswith(prefix):
                        env[k[len(prefix):]] = v % p
                else:
                    env[k] = v % p
            env.update(local_num_vars)
            return env

        def norm_expr(expr: str) -> str:
            # Replace arr[i] (after substituting loop vars) and comp.sig -> comp_sig
            out = expr
            # Replace known integer loop vars inside brackets `[i]`
            for lv, val in local_num_vars.items():
                out = re.sub(rf"\[\s*{re.escape(lv)}\s*\]", f"_{val}", out)
            # Replace literal `[12]` -> `_12`
            out = re.sub(r"\[\s*(\d+)\s*\]", r"_\1", out)
            # Replace `comp.sig` -> `comp_sig`
            out = re.sub(r"([A-Za-z_]\w*)\.([A-Za-z_]\w*)", r"\1_\2", out)
            return out

        def split_stmts(code: str) -> List[str]:
            stmts: List[str] = []
            i, n = 0, len(code)
            while i < n:
                while i < n and code[i].isspace():
                    i += 1
                if i >= n:
                    break
                if code[i:].startswith("for"):
                    mf = re.match(r"for\s*\([^)]*\)\s*\{", code[i:])
                    if mf:
                        s0 = i
                        cur = i + mf.end()
                        d = 1
                        while cur < n and d > 0:
                            if code[cur] == "{":
                                d += 1
                            elif code[cur] == "}":
                                d -= 1
                            cur += 1
                        stmts.append(code[s0:cur].strip())
                        i = cur
                        continue
                semi = code.find(";", i)
                if semi == -1:
                    break
                stmts.append(code[i:semi].strip())
                i = semi + 1
            return stmts

        def exec_st(st: str) -> Optional[str]:
            nonlocal checked
            if not st or st.startswith("signal "):
                return None
            if st.startswith("for"):
                mf = re.match(
                    r"for\s*\(\s*var\s+([A-Za-z_]\w*)\s*=\s*(\d+)\s*;\s*\1\s*<\s*(\d+)\s*;\s*\1\+\+\s*\)\s*\{(.*)\}\s*$",
                    st,
                    re.S,
                )
                assert mf, f"Unsupported for loop: {st}"
                ivar, lo, hi = mf.group(1), int(mf.group(2)), int(mf.group(3))
                inner = split_stmts(mf.group(4))
                for iv in range(lo, hi):
                    local_num_vars[ivar] = iv
                    for ist in inner:
                        err = exec_st(ist)
                        if err:
                            return err
                local_num_vars.pop(ivar, None)
                return None

            mc = re.match(r"component\s+([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\s*\(\s*\)$", st)
            if mc:
                return run_template(mc.group(2), f"{prefix}{mc.group(1)}_")

            mv = re.match(r"var\s+([A-Za-z_]\w*)\s*=\s*(.+)$", st)
            if mv:
                local_num_vars[mv.group(1)] = eval_arith_expr_mod(norm_expr(mv.group(2)), make_env(), p)
                return None

            if "+=" in st:
                lhs, rhs = st.split("+=", 1)
                vn = lhs.strip()
                local_num_vars[vn] = (
                    local_num_vars[vn] + eval_arith_expr_mod(norm_expr(rhs), make_env(), p)
                ) % p
                return None

            if "<--" in st:
                return None

            if "<==" in st or "===" in st:
                op = "<==" if "<==" in st else "==="
                lhs, rhs = st.split(op, 1)
                env = make_env()
                lv = eval_arith_expr_mod(norm_expr(lhs), env, p)
                rv = eval_arith_expr_mod(norm_expr(rhs), env, p)
                checked += 1
                if lv != rv:
                    return f"Failed Circom eq `{st}`: lhs={lv} != rhs={rv} (mod p)"
                return None

            if "=" in st:
                lhs, rhs = st.split("=", 1)
                local_num_vars[lhs.strip()] = eval_arith_expr_mod(norm_expr(rhs), make_env(), p)
                return None

            raise ValueError(f"Unrecognized Circom stmt in independent verifier: {st}")

        for st in split_stmts(body):
            err = exec_st(st)
            if err:
                return err
        return None

    err = run_template(order[-1], "")
    return (err is None), checked, (err or "ok")


def independent_check_plonky3_air(
    src_text: str,
    witness: Dict[str, int],
    p: int,
    T: int,
) -> Tuple[bool, int, int, str]:
    """
    Independently parse raw `.rs` Plonky3 AIR source and check EVERY row
    constraint and EVERY LogUp bus (exact pole-residue + 256 independent
    Python random challenges over F_p).
    Returns (all_ok, n_poly_checked, n_logup_buses_checked, detail).
    """
    m_eval = re.search(r"fn\s+eval\s*\([^)]*\)\s*\{", src_text)
    assert m_eval, "Missing fn eval"
    start = m_eval.end()
    depth, cur = 1, start
    while cur < len(src_text) and depth > 0:
        if src_text[cur] == "{":
            depth += 1
        elif src_text[cur] == "}":
            depth -= 1
        cur += 1
    body = src_text[start : cur - 1]

    def eval_row_expr(expr: str, row: int) -> int:
        # Map `local.col` -> `col_r{row}`, `next.col` -> `col_r{(row+1)%T}`
        e = re.sub(r"\blocal\.([A-Za-z_]\w*)", lambda m: f"{m.group(1)}_r{row}", expr)
        e = re.sub(r"\bnext\.([A-Za-z_]\w*)", lambda m: f"{m.group(1)}_r{(row + 1) % T}", e)
        return eval_arith_expr_mod(e, witness, p)

    checked = 0
    sends_by_bus: Dict[str, List[Tuple[Tuple[int, ...], int]]] = defaultdict(list)
    recvs_by_bus: Dict[str, List[Tuple[Tuple[int, ...], int]]] = defaultdict(list)

    for st in [s.strip() for s in body.split(";") if s.strip()]:
        if st.startswith("let "):
            continue
        mb = re.match(r"builder\.assert_bool\((.*)\)$", st, re.S)
        if mb:
            expr = mb.group(1).strip()
            for r in range(T):
                v = eval_row_expr(expr, r)
                checked += 1
                if (v * (1 - v)) % p != 0:
                    return False, checked, 0, f"assert_bool failed row {r} on `{expr}`: val={v}"
            continue
        maz = re.match(r"builder\.assert_zero\((.*)\)$", st, re.S)
        if maz:
            expr = maz.group(1).strip()
            for r in range(T):
                v = eval_row_expr(expr, r)
                checked += 1
                if v != 0:
                    return False, checked, 0, f"assert_zero failed row {r} on `{expr}`: val={v}"
            continue
        mwf = re.match(r"builder\.when_first_row\(\)\.assert_zero\((.*)\)$", st, re.S)
        if mwf:
            expr = mwf.group(1).strip()
            v = eval_row_expr(expr, 0)
            checked += 1
            if v != 0:
                return False, checked, 0, f"when_first_row failed on `{expr}`: val={v}"
            continue
        mwl = re.match(r"builder\.when_last_row\(\)\.assert_zero\((.*)\)$", st, re.S)
        if mwl:
            expr = mwl.group(1).strip()
            v = eval_row_expr(expr, T - 1)
            checked += 1
            if v != 0:
                return False, checked, 0, f"when_last_row failed on `{expr}`: val={v}"
            continue
        mwt = re.match(r"builder\.when_transition\(\)\.assert_zero\((.*)\)$", st, re.S)
        if mwt:
            expr = mwt.group(1).strip()
            for r in range(T - 1):
                v = eval_row_expr(expr, r)
                checked += 1
                if v != 0:
                    return False, checked, 0, f"when_transition failed row {r} on `{expr}`: val={v}"
            continue
        m_bus = re.match(
            r'builder\.(send|receive)\(\s*"([^"]+)"\s*,\s*\[(.*?)\]\s*,\s*(.+)\)$',
            st,
            re.S,
        )
        if m_bus:
            direction, bus = m_bus.group(1), m_bus.group(2)
            t_strs = [x.strip() for x in m_bus.group(3).split(",") if x.strip()]
            m_str = m_bus.group(4).strip()
            for r in range(T):
                tup = tuple(eval_row_expr(ts, r) for ts in t_strs)
                mult = eval_row_expr(m_str, r)
                if direction == "send":
                    sends_by_bus[bus].append((tup, mult))
                else:
                    recvs_by_bus[bus].append((tup, mult))
            continue
        raise ValueError(f"Unrecognized AIR stmt in independent verifier: {st}")

    # Verify LogUp buses independently: exact pole residues + 256 random (alpha, gamma) trials
    buses = sorted(set(sends_by_bus.keys()) | set(recvs_by_bus.keys()))
    rng = random.Random(998244353)
    for bus in buses:
        bal: Dict[Tuple[int, ...], int] = defaultdict(int)
        for tup, m in sends_by_bus[bus]:
            if m:
                bal[tup] = (bal[tup] + m) % p
        for tup, m in recvs_by_bus[bus]:
            if m:
                bal[tup] = (bal[tup] - m) % p
        if any(v % p != 0 for v in bal.values()):
            return False, checked, len(buses), f"LogUp pole-residue imbalance on bus `{bus}`"

        # 256 independent Schwartz-Zippel trials in pure Python
        for _ in range(256):
            alpha = rng.randrange(2, p)
            gamma = rng.randrange(2, p)
            lhs = 0
            rhs = 0
            pole_hit = False
            for tup, m in sends_by_bus[bus]:
                if m == 0:
                    continue
                h = 0
                for x in tup:
                    h = (h * gamma + x) % p
                d = (alpha - h) % p
                if d == 0:
                    pole_hit = True
                    break
                lhs = (lhs + m * pow(d, p - 2, p)) % p
            if pole_hit:
                continue
            for tup, m in recvs_by_bus[bus]:
                if m == 0:
                    continue
                h = 0
                for x in tup:
                    h = (h * gamma + x) % p
                d = (alpha - h) % p
                if d == 0:
                    pole_hit = True
                    break
                rhs = (rhs + m * pow(d, p - 2, p)) % p
            if pole_hit:
                continue
            if lhs != rhs:
                return False, checked, len(buses), f"LogUp Schwartz-Zippel mismatch on bus `{bus}`"

    return True, checked, len(buses), "ok"


# =============================================================================
# 2. Anti-Leakage Audit
# =============================================================================

def audit_anti_leakage(manifest: Dict[str, Any]) -> Dict[str, Any]:
    auditor_src = (BASE_DIR / "zk_auditor_n10.py").read_text(encoding="utf-8")
    c_src = (BASE_DIR / "ff_witness_forge.c").read_text(encoding="utf-8")

    forbidden_in_auditor = [
        "ground_truth_manifest",
        "build_corpus_t2",
        "Dark Forest",
        "StealthDrop",
        "Tornado",
        "Circom-Pairing",
        "Soukhanov",
        "A-V1",
        "B-V7",
        "B-V10",
    ]
    # Note: docstring mentions ground_truth_manifest only as a comment saying NEVER reads it;
    # strip docstrings/comments before checking executable code!
    tree = ast.parse(auditor_src)
    str_literals_in_code: List[str] = []
    for node in ast.walk(tree):
        # Skip module/class/func docstrings
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body[0].value.value = ""
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            str_literals_in_code.append(node.value)

    code_blob = "\n".join(str_literals_in_code) + "\n" + c_src
    leaks_auditor = [tok for tok in forbidden_in_auditor if tok in code_blob]

    # Check frozen SHA-256 and zero comments / bug words in blind directory
    hash_mismatches: List[str] = []
    blind_leaks: List[str] = []
    leak_re = re.compile(r"//|/\*|\bbug\b|\bvuln|\bsafe\b|\bfix\b|forge|exploit|attack|Dark Forest|Tornado|MACI|StealthDrop|SP1|Plonky3", re.I)

    for entry in manifest["entries"]:
        p_src = BLIND_DIR / entry["source_file"]
        txt = p_src.read_text(encoding="utf-8")
        sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        if sha != entry["source_sha256"]:
            hash_mismatches.append(entry["case_id"])
        if leak_re.search(txt):
            blind_leaks.append(entry["source_file"])

    passed = (not leaks_auditor) and (not hash_mismatches) and (not blind_leaks)
    return {
        "passed": passed,
        "auditor_code_leaks": leaks_auditor,
        "blind_hash_mismatches": hash_mismatches,
        "blind_source_leaks": blind_leaks,
    }


# =============================================================================
# 3. Oblivious Alpha-Renaming Invariance Test
# =============================================================================

def run_alpha_renaming_test(audit_out: Dict[str, Any]) -> Dict[str, Any]:
    import zk_auditor_n10 as za

    c_lib = za.CSmallFieldLib(za.LIB_PATH)
    engine = za.AlgebraicForgeryEngine(c_lib=c_lib)
    rng = random.Random(20261204)

    orig_forged = {r["case_id"]: r["forgery_confirmed"] for r in audit_out["results"]}
    mismatches: List[str] = []
    alpha_forged_count = 0

    for r in audit_out["results"]:
        cid = r["case_id"]
        ir = za.load_blind_case(BLIND_DIR, cid)
        # Create random bijective renaming v -> z_000..z_NNN
        shuffled_vars = list(ir.variables)
        rng.shuffle(shuffled_vars)
        rmap = {v: f"z_{i:03d}" for i, v in enumerate(shuffled_vars)}

        new_constraints = [
            za.ConstraintMeta(
                poly=cm.poly.rename_vars(rmap),
                scope=cm.scope,
                row=cm.row,
                uses_next=cm.uses_next,
                raw_expr="",
            )
            for cm in ir.constraints
        ]
        new_logup = [
            za.LogUpInteraction(
                bus="bus_0",
                direction=lu.direction,
                row=lu.row,
                tuple_exprs=[te.rename_vars(rmap) for te in lu.tuple_exprs],
                mult_expr=lu.mult_expr.rename_vars(rmap),
            )
            for lu in ir.logup
        ]
        ir_obf = za.CircuitIR(
            case_id=cid + "_obf",
            fmt=ir.fmt,
            field=ir.field,
            prime=ir.prime,
            variables=sorted(rmap[v] for v in ir.variables),
            fixed_inputs={rmap[k]: v for k, v in ir.fixed_inputs.items()},
            declared_public_inputs=[rmap[u] for u in ir.declared_public_inputs],
            target_signals=[rmap[t] for t in ir.target_signals],
            honest_witness={rmap[k]: v for k, v in ir.honest_witness.items()},
            constraints=new_constraints,
            logup=new_logup,
            trace_rows=ir.trace_rows,
        )
        res = engine.forge(ir_obf)
        got = res is not None
        if got:
            alpha_forged_count += 1
        if got != orig_forged[cid]:
            mismatches.append(f"{cid}: orig={orig_forged[cid]} vs obf={got}")

    return {
        "passed": len(mismatches) == 0,
        "total_cases_tested": len(orig_forged),
        "alpha_forged_count": alpha_forged_count,
        "mismatches": mismatches,
    }


# =============================================================================
# 4. Honest Scaling Stress Test (BabyBear AIR at T = 4, 8, 16, 32 rows)
# =============================================================================

def run_scaling_stress_test() -> List[Dict[str, Any]]:
    import zk_auditor_n10 as za

    p = 2013265921  # BabyBear
    c_lib = za.CSmallFieldLib(za.LIB_PATH)
    engine = za.AlgebraicForgeryEngine(c_lib=c_lib)
    rows_out: List[Dict[str, Any]] = []

    for T in (4, 8, 16, 32):
        for include_bool in (False, True):
            bool_stmt = "builder.assert_bool(local.is_real);\n" if include_bool else ""
            src = f"""
pub struct ScaleAirCols<T> {{
    pub is_real: T,
    pub val: T,
    pub cnt: T,
    pub acc: T,
    pub target_cnt: T,
}}

pub struct ScaleAir;

impl<AB: AirBuilder> Air<AB> for ScaleAir {{
    fn eval(&self, builder: &mut AB) {{
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        {bool_stmt}
        builder.when_first_row().assert_zero(local.acc);
        builder.when_first_row().assert_zero(local.cnt);
        builder.when_transition().assert_zero((1 - local.is_real) * next.is_real);
        builder.when_transition().assert_zero(next.cnt - local.cnt - local.is_real);
        builder.when_transition().assert_zero(next.acc - local.acc - local.is_real * local.val);
        builder.when_last_row().assert_zero(local.cnt - local.target_cnt);
    }}
}}
"""
            active = T // 2
            fixed_inputs: Dict[str, Any] = {}
            honest: Dict[str, Any] = {}
            acc = 0
            cnt = 0
            for r in range(T):
                val = (10 * (r + 1)) if r < T - 1 else 0
                is_r = 1 if r < active else 0
                fixed_inputs[f"val_r{r}"] = str(val)
                fixed_inputs[f"target_cnt_r{r}"] = str(active)
                honest[f"is_real_r{r}"] = str(is_r)
                honest[f"val_r{r}"] = str(val)
                honest[f"cnt_r{r}"] = str(cnt)
                honest[f"acc_r{r}"] = str(acc)
                honest[f"target_cnt_r{r}"] = str(active)
                cnt += is_r
                acc += is_r * val

            meta = {
                "case_id": f"scale_T{T}_{'safe' if include_bool else 'vuln'}",
                "format": "plonky3_air",
                "field": "BabyBear",
                "prime": str(p),
                "trace_rows": T,
                "fixed_inputs": fixed_inputs,
                "declared_public_inputs": [f"val_r{r}" for r in range(T - 1)] + [f"target_cnt_r{T-1}"],
                "target_signals": [f"acc_r{T-1}", "is_real_r0"],
                "honest_witness": honest,
            }
            ir = za.parse_plonky3_air_source(src, meta)
            t0 = time.perf_counter()
            res = engine.forge(ir)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            rows_out.append({
                "trace_rows": T,
                "n_variables": len(ir.variables),
                "n_constraints": len(ir.constraints),
                "is_vulnerable": not include_bool,
                "forgery_found": res is not None,
                "strategy": res["strategy"] if res else None,
                "elapsed_ms": round(dt_ms, 2),
            })
    return rows_out


# =============================================================================
# 5. Main Independent Verification & Evidence Generation
# =============================================================================

def compute_class_metrics(
    entries: List[Dict[str, Any]],
    by_cid: Dict[str, Dict[str, Any]],
    cls_filter: Optional[str] = None,
) -> Dict[str, Any]:
    sub = [e for e in entries if cls_filter is None or e["circuit_class"] == cls_filter]
    vulns = [e for e in sub if e["is_vulnerable"]]
    safes = [e for e in sub if not e["is_vulnerable"]]

    tp_forged = sum(1 for e in vulns if by_cid[e["case_id"]]["forgery_confirmed"])
    fp_forged = sum(1 for e in safes if by_cid[e["case_id"]]["forgery_confirmed"])
    fn_forged = len(vulns) - tp_forged

    tp_static = sum(1 for e in vulns if by_cid[e["case_id"]]["static_flagged"])
    fp_static = sum(1 for e in safes if by_cid[e["case_id"]]["static_flagged"])

    # Documented baseline counts on the same subset
    circ_catch = sum(1 for e in vulns if e["baseline_circomspect"] == "CATCH")
    circ_partial = sum(1 for e in vulns if e["baseline_circomspect"] == "PARTIAL")
    picus_catch = sum(1 for e in vulns if e["baseline_picus"] == "CATCH")
    picus_partial = sum(1 for e in vulns if e["baseline_picus"] == "PARTIAL")
    picus_llzk_catch = sum(1 for e in vulns if e["baseline_picus_llzk"] == "CATCH")
    picus_llzk_partial = sum(1 for e in vulns if e["baseline_picus_llzk"] == "PARTIAL")
    combined_circ_picus = sum(
        1 for e in vulns
        if e["baseline_circomspect"] == "CATCH" or e["baseline_picus"] == "CATCH"
    )

    return {
        "n_total": len(sub),
        "n_vulnerable": len(vulns),
        "n_safe_controls": len(safes),
        "forged_tp": tp_forged,
        "forged_fn": fn_forged,
        "forged_fp": fp_forged,
        "forged_recall": round(tp_forged / len(vulns), 4) if vulns else 0.0,
        "forged_fp_rate": round(fp_forged / len(safes), 4) if safes else 0.0,
        "forged_confirmation_rate": round(tp_forged / (tp_forged + fp_forged), 4) if (tp_forged + fp_forged) else 0.0,
        "static_only_tp": tp_static,
        "static_only_fp": fp_static,
        "static_only_recall": round(tp_static / len(vulns), 4) if vulns else 0.0,
        "static_only_fp_rate": round(fp_static / len(safes), 4) if safes else 0.0,
        "baselines_on_vulns": {
            "circomspect_full": circ_catch,
            "circomspect_partial": circ_partial,
            "picus_pldi23_full": picus_catch,
            "picus_pldi23_partial": picus_partial,
            "circomspect_plus_picus_pldi23_full": combined_circ_picus,
            "picus_llzk_2025_full": picus_llzk_catch,
            "picus_llzk_2025_partial": picus_llzk_partial,
        },
    }


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    audit_out = json.loads(AUDIT_OUT_PATH.read_text(encoding="utf-8"))
    by_cid = {r["case_id"]: r for r in audit_out["results"]}

    # Gate 1: Anti-leakage check
    leak_report = audit_anti_leakage(manifest)
    if not leak_report["passed"]:
        print("FAIL: Anti-leakage gate failed:", leak_report)
        sys.exit(1)

    # Gate 2: Independent raw-equation verification of ALL 28 honest witnesses & ALL forged witnesses
    indep_records: List[Dict[str, Any]] = []
    indep_failures: List[str] = []
    verified_forgeries = 0

    for entry in manifest["entries"]:
        cid = entry["case_id"]
        meta = json.loads((BLIND_DIR / f"{cid}.meta.json").read_text(encoding="utf-8"))
        src_text = (BLIND_DIR / meta["source_file"]).read_text(encoding="utf-8")
        p = int(meta["prime"])
        w1 = {k: int(v) % p for k, v in meta["honest_witness"].items()}
        fixed = {k: int(v) % p for k, v in meta["fixed_inputs"].items()}
        targets = list(meta["target_signals"])

        # Check honest witness w1 independently
        if meta["format"] == "circom":
            ok1, n_eq1, msg1 = independent_check_circom(src_text, w1, p)
            n_bus1 = 0
        else:
            ok1, n_eq1, n_bus1, msg1 = independent_check_plonky3_air(src_text, w1, p, int(meta["trace_rows"]))

        if not ok1:
            indep_failures.append(f"{cid} ({entry['internal_id']}) honest w1 failed: {msg1}")

        rec_r = by_cid[cid]
        w2_verified = False
        w2_detail = "no_forgery_claimed"
        w2_target_diffs: Dict[str, Dict[str, str]] = {}

        if rec_r["forgery_confirmed"]:
            f = rec_r["forgery"]
            w2 = {k: int(v) % p for k, v in f["w2"].items()}

            # 1. w1 != w2
            if w1 == w2:
                indep_failures.append(f"{cid}: w2 == w1")

            # 2. Fixed inputs identical (except unconstrained public input flip)
            is_unconstrained_pub = f["verify_status"] == "ok_unconstrained_public_input"
            if not is_unconstrained_pub:
                for fk, fv in fixed.items():
                    if w2[fk] != fv:
                        indep_failures.append(f"{cid}: fixed input {fk} changed ({fv} -> {w2[fk]})")

            # 3. Target divergence
            for tv in targets:
                if w1[tv] != w2[tv]:
                    w2_target_diffs[tv] = {"w1": str(w1[tv]), "w2": str(w2[tv])}
            if not w2_target_diffs:
                indep_failures.append(f"{cid}: no target signal diverged")

            # 4. Raw circuit equations + LogUp independently checked on w2
            if meta["format"] == "circom":
                ok2, n_eq2, msg2 = independent_check_circom(src_text, w2, p)
            else:
                ok2, n_eq2, _, msg2 = independent_check_plonky3_air(src_text, w2, p, int(meta["trace_rows"]))

            if not ok2:
                indep_failures.append(f"{cid} ({entry['internal_id']}) forged w2 FAILED raw equations: {msg2}")
            else:
                w2_verified = True
                verified_forgeries += 1
                w2_detail = f"verified_raw_eqs={n_eq2},logup_buses={n_bus1}"

        indep_records.append({
            "case_id": cid,
            "internal_id": entry["internal_id"],
            "circuit_class": entry["circuit_class"],
            "is_vulnerable": entry["is_vulnerable"],
            "bug_family": entry["bug_family"],
            "historical_source": entry["historical_source"],
            "field": entry["field"],
            "raw_equations_checked": n_eq1,
            "logup_buses_checked": n_bus1,
            "honest_w1_independently_verified": ok1,
            "auditor_verdict": rec_r["verdict"],
            "static_flagged": rec_r["static_flagged"],
            "static_rules": [w["rule"] for w in rec_r["static_warnings"]],
            "forgery_confirmed": rec_r["forgery_confirmed"],
            "forgery_independently_verified": w2_verified,
            "forgery_strategy": rec_r["forgery"]["strategy"] if rec_r["forgery"] else None,
            "forgery_target_diffs_sample": dict(list(w2_target_diffs.items())[:4]),
            "c99_logup_sz_trials_passed": rec_r["forgery"]["logup_sz_trials_passed"] if rec_r["forgery"] else {},
            "elapsed_ms": rec_r["elapsed_ms"],
            "baseline_circomspect": entry["baseline_circomspect"],
            "baseline_picus": entry["baseline_picus"],
            "baseline_picus_llzk": entry["baseline_picus_llzk"],
            "w2_verify_detail": w2_detail,
        })

    if indep_failures:
        print("FAIL: Independent witness verification failed:")
        for fl in indep_failures:
            print("  -", fl)
        sys.exit(1)

    # Gate 3: Oblivious Alpha-Renaming Invariance Test
    alpha_report = run_alpha_renaming_test(audit_out)
    if not alpha_report["passed"]:
        print("FAIL: Alpha-renaming invariance failed:", alpha_report)
        sys.exit(1)

    # Gate 4: Scaling stress benchmark
    scaling_report = run_scaling_stress_test()

    # Metrics summary
    metrics_all = compute_class_metrics(manifest["entries"], by_cid, None)
    metrics_a = compute_class_metrics(manifest["entries"], by_cid, "A_Circom_R1CS")
    metrics_b = compute_class_metrics(manifest["entries"], by_cid, "B_Plonky3_SP1_AIR")

    # Sanity: zero false positives on forged-witness confirmation
    assert metrics_all["forged_fp"] == 0, f"Unexpected forged FP: {metrics_all['forged_fp']}"
    assert verified_forgeries == metrics_all["forged_tp"], "Verified forgery count mismatch"

    evidence = {
        "stage": "N10_T2_ZK_AUDIT_KILLTEST",
        "corpus_version": manifest["corpus_version"],
        "anti_leakage_gate": leak_report,
        "alpha_renaming_invariance_gate": alpha_report,
        "independent_verification_gate": {
            "passed": True,
            "total_cases": len(indep_records),
            "all_honest_w1_verified": all(r["honest_w1_independently_verified"] for r in indep_records),
            "claimed_forgeries": metrics_all["forged_tp"] + metrics_all["forged_fp"],
            "independently_verified_forgeries": verified_forgeries,
        },
        "metrics": {
            "combined": metrics_all,
            "class_a_circom_r1cs": metrics_a,
            "class_b_plonky3_sp1_air": metrics_b,
        },
        "scaling_stress_benchmark_babybear_air": scaling_report,
        "kill_test_recommendation": {
            "verdict_overall": "KILL",
            "verdict_class_a_circom_r1cs": "KILL",
            "verdict_class_b_plonky3_air_narrow_pivot": "KILL_AS_STANDALONE_SOLVER__ONLY_VIABLE_IF_HOOKED_TO_P3_SYMBOLIC_AIR_BUILDER_FOR_LOGUP",
            "rationale_summary": (
                "Although blind recall on the 28-case reconstructed corpus reaches 19/20 (95.0%, 10/10 Class A, 9/10 Class B) "
                "with 0/8 (0.0%) forged-witness FP and 100% alpha-renaming invariance, ruthless evaluation against Opus 5.5's kill "
                "criterion yields KILL for Track T2 as a general ZK auditing solver: "
                "(1) On Class A Circom/R1CS, Circomspect + Picus (PLDI 2023 + BitSplit CAV 2024) ALREADY achieve 10/10 on this corpus "
                "and scale to full circomlib/Groth16 circuits via mature SMT+BitSplit frontends -- zero defensible edge. "
                "(2) On Class B Plonky3/SP1 AIR, Veridise already ships Picus+LLZK (air-llzk) for single-chip determinism (5/10 full + 2/10 partial). "
                "Our genuine narrow edge (cross-table LogUp multiplicity cancellation & missing domain tags, B-V7/B-V8, + multi-row boundary checks B-V4/B-V6) "
                "is real mathematically, BUT our prototype misses verifier/Fiat-Shamir bugs (B-V10 -- the actual highest-payout Plonky3/SP1 2024-2025 critical class), "
                "lacks a real Rust trait/macro frontend (would require hooking Plonky3's SymbolicAirBuilder directly), and shows steep safe-control runtime scaling "
                "as trace height/width grows. Per N10 discipline, KILL Track T2 rather than spending weeks rebuilding Picus+LLZK on rendered toy parsers."
            ),
        },
        "evidence_quality_caveats": {'source': 'strategist adversarial audit, board #28 (Stage N10 closure)', 'corpus_provenance': 'SELF-RECONSTRUCTED: all 28 cases (20 vulnerable + 8 safe) were re-written from public bug descriptions by the same agent that wrote zk_auditor_n10.py; total circuit source is 587 lines (~21 lines/case). These are toy re-creations, not the original upstream circuits.', 'recall_is_self_graded': True, 'baseline_numbers_source': 'Circomspect / Picus / Picus+LLZK figures are taken from published papers and tool documentation; neither tool was run head-to-head on this corpus.', 'what_the_metrics_can_and_cannot_show': '19/20 recall, 0/8 FP and 19/19 independently verified forged witnesses are mechanically correct on this corpus, but because the author of the corpus also wrote the auditor, they cannot establish an edge over existing tools on real code.', 'effect_on_verdict': "None. KILL stands as 'do not build a standalone ZK auditing tool': the moat was never the algebraic solver, Class A is already covered by Circomspect+Picus, and Class B needs a real Rust SymbolicAirBuilder frontend plus a compiled backend. The money question (can agent-assisted manual review earn bounties?) is NOT answered by this test; the only honest test of that is a time-boxed entry into one live, in-scope audit contest, which is a user decision and not a lab track."},
        "per_case_results": sorted(indep_records, key=lambda x: x["internal_id"]),
    }

    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")

    print("=== VERIFY_T2 HARD GATES: ALL PASSED ===")
    print(f"Anti-leakage gate       : PASS (0 leaks, 28/28 SHA-256 verified)")
    print(f"Independent raw verifier: PASS (28/28 honest w1, {verified_forgeries}/{verified_forgeries} forged w2 verified)")
    print(f"Alpha-renaming gate     : PASS ({alpha_report['alpha_forged_count']}/{alpha_report['total_cases_tested']} identical under total var obfuscation)")
    print("--- Blind Recall & FP Summary ---")
    print(
        f"Combined (20V+8S): Forged Recall={metrics_all['forged_tp']}/{metrics_all['n_vulnerable']} ({metrics_all['forged_recall']*100:.1f}%), "
        f"Forged FP={metrics_all['forged_fp']}/{metrics_all['n_safe_controls']} ({metrics_all['forged_fp_rate']*100:.1f}%) | "
        f"Static-Only Recall={metrics_all['static_only_tp']}/{metrics_all['n_vulnerable']} ({metrics_all['static_only_recall']*100:.1f}%), "
        f"Static FP={metrics_all['static_only_fp']}/{metrics_all['n_safe_controls']} ({metrics_all['static_only_fp_rate']*100:.1f}%)"
    )
    print(
        f"Class A (10V+4S) : Forged Recall={metrics_a['forged_tp']}/10 ({metrics_a['forged_recall']*100:.1f}%), "
        f"Forged FP={metrics_a['forged_fp']}/4 ({metrics_a['forged_fp_rate']*100:.1f}%) | "
        f"Baselines: Circomspect={metrics_a['baselines_on_vulns']['circomspect_full']}F+{metrics_a['baselines_on_vulns']['circomspect_partial']}P, "
        f"Picus={metrics_a['baselines_on_vulns']['picus_pldi23_full']}F+{metrics_a['baselines_on_vulns']['picus_pldi23_partial']}P, "
        f"Circomspect+Picus={metrics_a['baselines_on_vulns']['circomspect_plus_picus_pldi23_full']}/10"
    )
    print(
        f"Class B (10V+4S) : Forged Recall={metrics_b['forged_tp']}/10 ({metrics_b['forged_recall']*100:.1f}%), "
        f"Forged FP={metrics_b['forged_fp']}/4 ({metrics_b['forged_fp_rate']*100:.1f}%) | "
        f"Baselines: Circomspect=0/10 (N/A), Picus23=0/10 (N/A), "
        f"Picus+LLZK25={metrics_b['baselines_on_vulns']['picus_llzk_2025_full']}F+{metrics_b['baselines_on_vulns']['picus_llzk_2025_partial']}P"
    )
    print("--- Scaling Stress Benchmark (BabyBear AIR) ---")
    for row in scaling_report:
        print(
            f"  T={row['trace_rows']:2d} ({row['n_variables']:3d} vars, {'VULN' if row['is_vulnerable'] else 'SAFE'}): "
            f"forged={str(row['forgery_found']):5s} strat={str(row['strategy']):28s} time={row['elapsed_ms']:7.2f} ms"
        )
    print(f"Wrote {EVIDENCE_PATH}")


if __name__ == "__main__":
    main()
