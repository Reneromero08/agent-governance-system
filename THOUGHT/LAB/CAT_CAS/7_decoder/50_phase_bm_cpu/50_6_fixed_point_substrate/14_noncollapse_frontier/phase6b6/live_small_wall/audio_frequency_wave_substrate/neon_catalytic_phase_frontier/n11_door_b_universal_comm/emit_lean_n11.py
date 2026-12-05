#!/usr/bin/env python3
"""
Emit all Stage N11-B zero-Mathlib Lean 4.35.0 proof modules directly from verified
`witnesses_n11_comm.json` (zero manual transcription, zero Mathlib, zero `sorry`,
zero `native_decide`).

Uses additive `.addOut` sub-chunking + `exec6PolyAux_append` chaining so every Lean
kernel proof module stays small (< 320 terms per module, peak RAM < 5 GiB during both
`lake build` and sequential `leanchecker`)!

Generates:
  - CatalyticN11/SixRegM4SL2Par3T6{States,S0..S5,.lean}      (t=6, k1=2, k2=3 -> x^15, D=2^31*3^9)
  - CatalyticN11/SixRegM4SL3Par2T6{States,S*,.lean}          (t=6, k1=3, k2=2 -> x^15, S(m)=m^4+6m^2)
  - CatalyticN11/SixRegM4Par4T7{States,S*,.lean}             (t=7, k1=1, k2=4 -> x^21, eps=0.639151)
  - CatalyticN11/NonVacuity.lean
  - CatalyticN11.lean
  - AxiomAudit.lean
"""

import json
import pathlib
from collections import defaultdict
import sympy as sp

HERE = pathlib.Path(__file__).resolve().parent
LEAN_ROOT = HERE / "lean_proofs"
LEAN_DIR = LEAN_ROOT / "CatalyticN11"


def write_if_changed(path: pathlib.Path, content: str):
    if path.exists() and path.read_text() == content:
        return False
    path.write_text(content)
    return True


def fmt_int(z: int) -> str:
    return f"({z})" if z < 0 else str(z)


def fmt_terms2(terms) -> str:
    return "[" + ", ".join(f"({a}, {b}, {c})" for a, b, c in terms) + "]"


def fmt_terms3(terms) -> str:
    return "[" + ", ".join(f"({a}, {b}, {c}, {cf})" for a, b, c, cf in terms) + "]"


def fmt_terms4(terms) -> str:
    return "[" + ", ".join(f"({a}, {b}, {c}, {d}, {cf})" for a, b, c, d, cf in terms) + "]"


def fmt_terms5(terms) -> str:
    return "[" + ", ".join(f"({a}, {b}, {c}, {d}, {e}, {cf})" for a, b, c, d, e, cf in terms) + "]"


def fmt_poly6_chunk(items) -> str:
    return "[" + ", ".join(
        f"(\u27e8{m[0]}, {m[1]}, {m[2]}, {m[3]}, {m[4]}, {m[5]}\u27e9, {cf})" for m, cf in items
    ) + "]"


def emit_chunked_list(prefix: str, ty: str, items, fmt_fn, chunk_size: int = 24, is_private: bool = True):
    vis = "private " if is_private else ""
    if not items:
        return [f"{vis}def {prefix} : {ty} := []"]
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
    if len(chunks) == 1:
        return [f"{vis}def {prefix} : {ty} := {fmt_fn(chunks[0])}"]
    out = []
    names = []
    for ci, ch in enumerate(chunks):
        nm = f"{prefix}_c{ci}"
        names.append(nm)
        out.append(f"private def {nm} : {ty} := {fmt_fn(ch)}")
    out.append(f"{vis}def {prefix} : {ty} := List.flatten [" + ", ".join(names) + "]")
    return out


def find_small_good_prime(D: int):
    p = 5
    while True:
        if sp.isprime(p) and (D % p) != 0:
            inv = pow(D % p, p - 2, p)
            return p, inv
        p += 2


def p6_add(a, b, s=1):
    r = dict(a)
    if s == 0:
        return r
    for k, v in b.items():
        nv = r.get(k, 0) + s * v
        if nv:
            r[k] = nv
        else:
            r.pop(k, None)
    return r


def p6_mul(a, b):
    r = defaultdict(int)
    for k1, v1 in a.items():
        for k2, v2 in b.items():
            r[(k1[0]+k2[0], k1[1]+k2[1], k1[2]+k2[2], k1[3]+k2[3], k1[4]+k2[4], k1[5]+k2[5])] += v1 * v2
    return {k: v for k, v in r.items() if v}


def p6_pow(p, e):
    res = {(0, 0, 0, 0, 0, 0): 1}
    b = p
    while e:
        if e & 1:
            res = p6_mul(res, b)
        b = p6_mul(b, b)
        e >>= 1
    return res


def p6_sorted(d):
    return sorted(d.items())


def apply_F_to_po(po, ps, F_terms):
    mx = [max((tm[j] for tm in F_terms), default=0) for j in range(5)]
    pows = []
    for j in range(5):
        lst = [{(0, 0, 0, 0, 0, 0): 1}]
        for _ in range(mx[j]):
            lst.append(p6_mul(lst[-1], ps[j]))
        pows.append(lst)
    out = dict(po)
    for a, b, c, d, e, cf in F_terms:
        if cf == 0:
            continue
        mon = {(0, 0, 0, 0, 0, 0): 1}
        if a: mon = p6_mul(mon, pows[0][a])
        if b: mon = p6_mul(mon, pows[1][b])
        if c: mon = p6_mul(mon, pows[2][c])
        if d: mon = p6_mul(mon, pows[3][d])
        if e: mon = p6_mul(mon, pows[4][e])
        out = p6_add(out, mon, int(cf))
    return out


def compute_6reg_states_and_chunks(w, kind, max_terms_per_chunk=None):
    """
    Replay step-by-step in exact Z[x, r1..r5].
    If max_terms_per_chunk is None (or step 0 with trivial work regs), keeps 1 module per step.
    Otherwise splits step k's F (sorted by (e, d, c, b, a) for tight Horner trees) into
    additive `.addOut` chunks of <= max_terms_per_chunk terms!
    """
    po = {}
    p1 = {(0, 1, 0, 0, 0, 0): 1}
    p2 = {(0, 0, 1, 0, 0, 0): 1}
    p3 = {(0, 0, 0, 1, 0, 0): 1}
    p4 = {(0, 0, 0, 0, 1, 0): 1}
    p5 = {(0, 0, 0, 0, 0, 1): 1}
    X = {(1, 0, 0, 0, 0, 0): 1}

    boundary_states = [(p6_sorted(po), p6_sorted(p1), p6_sorted(p2), p6_sorted(p3), p6_sorted(p4), p6_sorted(p5))]
    step_plans = []

    for st in w["steps"]:
        k = int(st["k"])
        alpha = int(st["alpha"])
        # Pre half-shears
        if kind == "par4":
            hs = [int(st["H_half_quads"][vj][0][1]) if st["H_half_quads"][vj] else 0 for vj in range(4)]
            p1_sq = p6_mul(p1, p1)
            p2 = p6_add(p2, p1_sq, hs[0])
            p3 = p6_add(p3, p1_sq, hs[1])
            p4 = p6_add(p4, p1_sq, hs[2])
            p5 = p6_add(p5, p1_sq, hs[3])
            pre_expr = f"[.addWorkR2 {fmt_int(hs[0])} 2, .addWorkR3 [(2, 0, {fmt_int(hs[1])})], .addWorkR4 [(2, 0, 0, {fmt_int(hs[2])})], .addWorkR5 [(2, 0, 0, 0, {fmt_int(hs[3])})]]"
            post_expr = f"[.addWorkR2 {fmt_int(hs[0])} 2, .addWorkR3 [(2, 0, {fmt_int(hs[1])})], .addWorkR4 [(2, 0, 0, {fmt_int(hs[2])})], .addWorkR5 [(2, 0, 0, 0, {fmt_int(hs[3])})], .addInputR1 {fmt_int(alpha)}]"
            full_step_fn = lambda fname, hs=hs, alpha=alpha: f"step6Par4 {fmt_int(hs[0])} {fmt_int(hs[1])} {fmt_int(hs[2])} {fmt_int(hs[3])} {fname} {fmt_int(alpha)}"
        elif kind == "sl2_par3":
            dhs = []
            for vj in range(3):
                dh = {}
                for a, b, cf in st["H_half_quads"][vj]:
                    term = {(0, 0, 0, 0, 0, 0): int(cf)}
                    if a: term = p6_mul(term, p6_pow(p1, a))
                    if b: term = p6_mul(term, p6_pow(p2, b))
                    dh = p6_add(dh, term)
                dhs.append(dh)
            p3 = p6_add(p3, dhs[0])
            p4 = p6_add(p4, dhs[1])
            p5 = p6_add(p5, dhs[2])
            h3 = [(a, b, cf) for a, b, cf in st["H_half_quads"][0]]
            h4 = [(a, b, 0, cf) for a, b, cf in st["H_half_quads"][1]]
            h5 = [(a, b, 0, 0, cf) for a, b, cf in st["H_half_quads"][2]]
            q2 = int(st["sl_ratios"][1])
            pre_expr = f"[.addWorkR3 {fmt_terms2(h3)}, .addWorkR4 {fmt_terms3(h4)}, .addWorkR5 {fmt_terms4(h5)}]"
            post_expr = f"[.addWorkR3 {fmt_terms2(h3)}, .addWorkR4 {fmt_terms3(h4)}, .addWorkR5 {fmt_terms4(h5)}, .addWorkR2 {fmt_int(-q2)} 1, .addInputR1 {fmt_int(alpha)}, .addWorkR2 {fmt_int(q2)} 1]"
            full_step_fn = lambda fname, h3=h3, h4=h4, h5=h5, q2=q2, alpha=alpha: f"step6SL2Par3 {fmt_terms2(h3)} {fmt_terms3(h4)} {fmt_terms4(h5)} {fname} {fmt_int(q2)} {fmt_int(alpha)}"
        elif kind == "sl3_par2":
            dhs = []
            for vj in range(2):
                dh = {}
                for a, b, c, cf in st["H_half_quads"][vj]:
                    term = {(0, 0, 0, 0, 0, 0): int(cf)}
                    if a: term = p6_mul(term, p6_pow(p1, a))
                    if b: term = p6_mul(term, p6_pow(p2, b))
                    if c: term = p6_mul(term, p6_pow(p3, c))
                    dh = p6_add(dh, term)
                dhs.append(dh)
            p4 = p6_add(p4, dhs[0])
            p5 = p6_add(p5, dhs[1])
            h4 = [(a, b, c, cf) for a, b, c, cf in st["H_half_quads"][0]]
            h5 = [(a, b, c, 0, cf) for a, b, c, cf in st["H_half_quads"][1]]
            q2 = int(st["sl_ratios"][1])
            q3 = int(st["sl_ratios"][2])
            pre_expr = f"[.addWorkR4 {fmt_terms3(h4)}, .addWorkR5 {fmt_terms4(h5)}]"
            post_expr = f"[.addWorkR4 {fmt_terms3(h4)}, .addWorkR5 {fmt_terms4(h5)}, .addWorkR2 {fmt_int(-q2)} 1, .addWorkR3 [(1, 0, {fmt_int(-q3)})], .addInputR1 {fmt_int(alpha)}, .addWorkR2 {fmt_int(q2)} 1, .addWorkR3 [(1, 0, {fmt_int(q3)})]]"
            full_step_fn = lambda fname, h4=h4, h5=h5, q2=q2, q3=q3, alpha=alpha: f"step6SL3Par2 {fmt_terms3(h4)} {fmt_terms4(h5)} {fname} {fmt_int(q2)} {fmt_int(q3)} {fmt_int(alpha)}"
        else:
            raise ValueError(kind)

        ps_mid = [p1, p2, p3, p4, p5]
        mid_work = (p6_sorted(p1), p6_sorted(p2), p6_sorted(p3), p6_sorted(p4), p6_sorted(p5))
        F_raw = st["F"]
        # Do not split step 0 (trivial initial work regs) or small steps
        if max_terms_per_chunk is None or k == 0 or len(F_raw) <= max_terms_per_chunk:
            po = apply_F_to_po(po, ps_mid, F_raw)
            chunks_info = None
        else:
            # Sort F by (e, d, c, b, a) descending so each chunk has tight Horner range!
            F_sorted = sorted(F_raw, key=lambda t: (t[4], t[3], t[2], t[1], t[0]), reverse=True)
            n_ch = (len(F_sorted) + max_terms_per_chunk - 1) // max_terms_per_chunk
            ch_sz = (len(F_sorted) + n_ch - 1) // n_ch
            chunks = [F_sorted[i : i + ch_sz] for i in range(0, len(F_sorted), ch_sz)]
            chunks_info = []
            for ci, ch in enumerate(chunks):
                delta = apply_F_to_po({}, ps_mid, ch)
                po = p6_add(po, delta)
                chunks_info.append({
                    "ci": ci,
                    "F_chunk": ch,
                    "delta": p6_sorted(delta),
                })

        # Post half-shears + SL input access
        if kind == "par4":
            p2 = p6_add(p2, p1_sq, hs[0])
            p3 = p6_add(p3, p1_sq, hs[1])
            p4 = p6_add(p4, p1_sq, hs[2])
            p5 = p6_add(p5, p1_sq, hs[3])
            p1 = p6_add(p1, X, alpha)
        elif kind == "sl2_par3":
            p3 = p6_add(p3, dhs[0])
            p4 = p6_add(p4, dhs[1])
            p5 = p6_add(p5, dhs[2])
            q2 = int(st["sl_ratios"][1])
            p2 = p6_add(p2, p1, -q2)
            p1 = p6_add(p1, X, alpha)
            p2 = p6_add(p2, p1, q2)
        elif kind == "sl3_par2":
            p4 = p6_add(p4, dhs[0])
            p5 = p6_add(p5, dhs[1])
            q2 = int(st["sl_ratios"][1])
            q3 = int(st["sl_ratios"][2])
            p2 = p6_add(p2, p1, -q2)
            p3 = p6_add(p3, p1, -q3)
            p1 = p6_add(p1, X, alpha)
            p2 = p6_add(p2, p1, q2)
            p3 = p6_add(p3, p1, q3)

        boundary_states.append((p6_sorted(po), p6_sorted(p1), p6_sorted(p2), p6_sorted(p3), p6_sorted(p4), p6_sorted(p5)))
        step_plans.append({
            "k": k,
            "F_raw": F_raw,
            "pre_expr": pre_expr,
            "post_expr": post_expr,
            "full_step_fn": full_step_fn,
            "mid_work": mid_work,
            "chunks_info": chunks_info,
        })

    N = int(w["degree"])
    D = int(w["D"])
    assert boundary_states[-1] == (
        [((N, 0, 0, 0, 0, 0), D)],
        [((0, 1, 0, 0, 0, 0), 1)],
        [((0, 0, 1, 0, 0, 0), 1)],
        [((0, 0, 0, 1, 0, 0), 1)],
        [((0, 0, 0, 0, 1, 0), 1)],
        [((0, 0, 0, 0, 0, 1), 1)],
    ), f"Step state mirror mismatch for {w['name']}!"
    return boundary_states, step_plans


def emit_modular_6reg(w, kind, mod_prefix, ns_sub, prog_name, thm_name, doc_title,
                      max_terms_per_chunk=None, hb_step=16000000):
    D = int(w["D"])
    N = int(w["degree"])
    t = int(w["t"])
    boundary_states, step_plans = compute_6reg_states_and_chunks(w, kind, max_terms_per_chunk)
    modules_created = []

    # 1a. Tiny WorkStates module (only work-register polynomials: ~5 KB!)
    ws_lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticN11.Poly6",
        "",
        f"/-! Tiny work-register `Poly6` states for `{prog_name}` (`{doc_title}`). -/",
        "",
        f"namespace CatalyticN11.{ns_sub}",
        "",
    ]
    for si, (_, p1, p2, p3, p4, p5) in enumerate(boundary_states):
        ws_lines.extend(emit_chunked_list(f"ws{si}_1", "Poly6", p1, fmt_poly6_chunk, chunk_size=20, is_private=False))
        ws_lines.extend(emit_chunked_list(f"ws{si}_2", "Poly6", p2, fmt_poly6_chunk, chunk_size=20, is_private=False))
        ws_lines.extend(emit_chunked_list(f"ws{si}_3", "Poly6", p3, fmt_poly6_chunk, chunk_size=20, is_private=False))
        ws_lines.extend(emit_chunked_list(f"ws{si}_4", "Poly6", p4, fmt_poly6_chunk, chunk_size=20, is_private=False))
        ws_lines.extend(emit_chunked_list(f"ws{si}_5", "Poly6", p5, fmt_poly6_chunk, chunk_size=20, is_private=False))
        ws_lines.append("")
    for plan in step_plans:
        k = plan["k"]
        p1, p2, p3, p4, p5 = plan["mid_work"]
        ws_lines.extend(emit_chunked_list(f"wp{k}_1", "Poly6", p1, fmt_poly6_chunk, chunk_size=20, is_private=False))
        ws_lines.extend(emit_chunked_list(f"wp{k}_2", "Poly6", p2, fmt_poly6_chunk, chunk_size=20, is_private=False))
        ws_lines.extend(emit_chunked_list(f"wp{k}_3", "Poly6", p3, fmt_poly6_chunk, chunk_size=20, is_private=False))
        ws_lines.extend(emit_chunked_list(f"wp{k}_4", "Poly6", p4, fmt_poly6_chunk, chunk_size=20, is_private=False))
        ws_lines.extend(emit_chunked_list(f"wp{k}_5", "Poly6", p5, fmt_poly6_chunk, chunk_size=20, is_private=False))
        ws_lines.append("")
    ws_lines.append(f"end CatalyticN11.{ns_sub}")
    write_if_changed(LEAN_DIR / f"{mod_prefix}WorkStates.lean", "\n".join(ws_lines) + "\n")
    modules_created.append(f"CatalyticN11.{mod_prefix}WorkStates")

    # 1b. States module (only step boundary output polynomials st0_o..st{t}_o)
    st_lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        f"import CatalyticN11.{mod_prefix}WorkStates",
        "",
        f"/-! Step-boundary symbolic `Poly6` states for `{prog_name}` (`{doc_title}`). -/",
        "",
        f"namespace CatalyticN11.{ns_sub}",
        "",
    ]
    for si, (po, _, _, _, _, _) in enumerate(boundary_states):
        st_lines.extend(emit_chunked_list(f"st{si}_o", "Poly6", po, fmt_poly6_chunk, chunk_size=20, is_private=False))
        st_lines.append(
            f"def bst{si} : Poly6 \u00d7 Poly6 \u00d7 Poly6 \u00d7 Poly6 \u00d7 Poly6 \u00d7 Poly6 := "
            f"(st{si}_o, ws{si}_1, ws{si}_2, ws{si}_3, ws{si}_4, ws{si}_5)"
        )
        st_lines.append("")
    st_lines.append(f"end CatalyticN11.{ns_sub}")
    write_if_changed(LEAN_DIR / f"{mod_prefix}States.lean", "\n".join(st_lines) + "\n")
    modules_created.append(f"CatalyticN11.{mod_prefix}States")

    # 2. Step (and independent delta sub-chunk) modules
    all_piece_defs = []
    all_piece_thms = []
    all_step_imports = []

    for plan in step_plans:
        k = plan["k"]
        if plan["chunks_info"] is None:
            mod_nm = f"{mod_prefix}S{k}"
            s_lines = [
                "-- SPDX-License-Identifier: Apache-2.0",
                f"import CatalyticN11.{mod_prefix}States",
                "",
                f"/-! Step `{k}` of `{prog_name}` (`exec6PolyAux step{k} bst{k} = bst{k+1}`). -/",
                "",
                f"namespace CatalyticN11.{ns_sub}",
                "",
            ]
            s_lines.extend(
                emit_chunked_list(
                    f"f_step{k}",
                    "List (Nat \u00d7 Nat \u00d7 Nat \u00d7 Nat \u00d7 Nat \u00d7 Int)",
                    plan["F_raw"],
                    fmt_terms5,
                    chunk_size=24,
                    is_private=True,
                )
            )
            s_lines.append("")
            s_lines.append(f"def step{k} : List Pass6PassiveInstr := {plan['full_step_fn'](f'f_step{k}')}")
            s_lines.append("")
            s_lines.append("set_option maxRecDepth 262144 in")
            s_lines.append(f"set_option maxHeartbeats {hb_step} in")
            s_lines.append(f"theorem hstep{k} : exec6PolyAux step{k} bst{k} = bst{k + 1} := rfl")
            s_lines.append("")
            s_lines.append(f"end CatalyticN11.{ns_sub}")
            write_if_changed(LEAN_DIR / f"{mod_nm}.lean", "\n".join(s_lines) + "\n")
            modules_created.append(f"CatalyticN11.{mod_nm}")
            all_step_imports.append(f"CatalyticN11.{mod_nm}")
            all_piece_defs.append(f"{ns_sub}.step{k}")
            all_piece_thms.append(f"{ns_sub}.hstep{k}")
        else:
            chunks_info = plan["chunks_info"]
            n_ch = len(chunks_info)
            chunk_mods = []
            for idx, ci_obj in enumerate(chunks_info):
                mod_nm = f"{mod_prefix}S{k}C{idx}"
                c_lines = [
                    "-- SPDX-License-Identifier: Apache-2.0",
                    f"import CatalyticN11.{mod_prefix}WorkStates",
                    "",
                    f"/-! Independent delta chunk `{idx}/{n_ch}` for step `{k}` of `{prog_name}`. -/",
                    "",
                    f"namespace CatalyticN11.{ns_sub}",
                    "",
                ]
                c_lines.extend(
                    emit_chunked_list(
                        f"f_s{k}_c{idx}",
                        "List (Nat \u00d7 Nat \u00d7 Nat \u00d7 Nat \u00d7 Nat \u00d7 Int)",
                        ci_obj["F_chunk"],
                        fmt_terms5,
                        chunk_size=24,
                        is_private=False,
                    )
                )
                c_lines.append("")
                c_lines.extend(
                    emit_chunked_list(
                        f"d_s{k}_c{idx}",
                        "Poly6",
                        ci_obj["delta"],
                        fmt_poly6_chunk,
                        chunk_size=20,
                        is_private=False,
                    )
                )
                c_lines.append("")
                c_lines.append("set_option maxRecDepth 262144 in")
                c_lines.append(f"set_option maxHeartbeats {hb_step} in")
                c_lines.append(
                    f"theorem hd{k}_{idx} : "
                    f"evalPentvarPoly6 wp{k}_1 wp{k}_2 wp{k}_3 wp{k}_4 wp{k}_5 f_s{k}_c{idx} = d_s{k}_c{idx} := rfl"
                )
                c_lines.append("")
                c_lines.append(f"end CatalyticN11.{ns_sub}")
                write_if_changed(LEAN_DIR / f"{mod_nm}.lean", "\n".join(c_lines) + "\n")
                modules_created.append(f"CatalyticN11.{mod_nm}")
                chunk_mods.append(f"CatalyticN11.{mod_nm}")

            # Step combiner module: pure Poly6.add (zero multiplications!)
            mod_nm = f"{mod_prefix}S{k}"
            s_lines = [
                "-- SPDX-License-Identifier: Apache-2.0",
                f"import CatalyticN11.{mod_prefix}States",
            ] + [f"import {cm}" for cm in chunk_mods] + [
                "",
                f"/-! Step `{k}` combiner for `{prog_name}` (pure `Poly6.add` over `{n_ch}` independent delta chunks). -/",
                "",
                f"namespace CatalyticN11.{ns_sub}",
                "",
                f"private def pre{k} : List Pass6PassiveInstr := {plan['pre_expr']}",
                f"private def post{k} : List Pass6PassiveInstr := {plan['post_expr']}",
                "",
                f"def step{k} : List Pass6PassiveInstr :=",
                f"  pre{k} ++ " + " ++ ".join(f"[.addOut f_s{k}_c{idx}]" for idx in range(n_ch)) + f" ++ post{k}",
                "",
                f"private theorem hpre{k} :",
                f"    exec6PolyAux pre{k} ([], ws{k}_1, ws{k}_2, ws{k}_3, ws{k}_4, ws{k}_5) =",
                f"      ([], wp{k}_1, wp{k}_2, wp{k}_3, wp{k}_4, wp{k}_5) := rfl",
                "",
                f"private theorem hpost{k} :",
                f"    exec6PolyAux post{k} ([], wp{k}_1, wp{k}_2, wp{k}_3, wp{k}_4, wp{k}_5) =",
                f"      ([], ws{k+1}_1, ws{k+1}_2, ws{k+1}_3, ws{k+1}_4, ws{k+1}_5) := rfl",
                "",
            ]
            sum_expr = f"st{k}_o"
            for idx in range(n_ch):
                sum_expr = f"Poly6.add ({sum_expr}) d_s{k}_c{idx}"
            s_lines.extend([
                "set_option maxRecDepth 262144 in",
                f"set_option maxHeartbeats {hb_step} in",
                f"private theorem hsum{k} : {sum_expr} = st{k+1}_o := rfl",
                "",
                f"theorem hstep{k} : exec6PolyAux step{k} bst{k} = bst{k + 1} := by",
                f"  unfold step{k} bst{k} bst{k + 1}",
                "  repeat rw [exec6PolyAux_append]",
                f"  rw [exec6PolyAux_workOnly pre{k} rfl st{k}_o _ _ _ _ _ _ _ _ _ _ hpre{k}]",
            ])
            for idx in range(n_ch):
                s_lines.append(f"  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd{k}_{idx}]")
            s_lines.extend([
                f"  rw [hsum{k}]",
                f"  exact exec6PolyAux_workOnly post{k} rfl st{k+1}_o _ _ _ _ _ _ _ _ _ _ hpost{k}",
                "",
                f"end CatalyticN11.{ns_sub}",
            ])
            write_if_changed(LEAN_DIR / f"{mod_nm}.lean", "\n".join(s_lines) + "\n")
            modules_created.append(f"CatalyticN11.{mod_nm}")
            all_step_imports.append(f"CatalyticN11.{mod_nm}")
            all_piece_defs.append(f"{ns_sub}.step{k}")
            all_piece_thms.append(f"{ns_sub}.hstep{k}")

    # 3. Master assembly module
    m_lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticN11.Poly6",
    ] + [f"import {imp}" for imp in all_step_imports] + [
        "",
        "/-!",
        f"# Stage N11-B World Record: `{prog_name}` ({doc_title})",
        "",
        f"Exact integer denominator `D = {D}` (bad primes `{w['bad_primes']}`).",
        "Strictly inside Vinciguerra Def. 2.2 passive-output 6-register model; verified over arbitrary `CRing R`.",
        "-/",
        "",
        "namespace CatalyticN11",
        "",
        "universe u",
        "",
        f"def {prog_name} : List Pass6PassiveInstr :=",
        "  " + " ++ ".join(all_piece_defs),
        "",
        f"theorem {prog_name}_accesses : Pass6PassiveProg.accesses {prog_name} = {t} := rfl",
        "",
        f"private theorem {prog_name}_cert :",
        f"    exec6Poly {prog_name} =",
        f"      ([(\u27e8{N}, 0, 0, 0, 0, 0\u27e9, {D})], [(\u27e80, 1, 0, 0, 0, 0\u27e9, 1)], [(\u27e80, 0, 1, 0, 0, 0\u27e9, 1)],",
        f"       [(\u27e80, 0, 0, 1, 0, 0\u27e9, 1)], [(\u27e80, 0, 0, 0, 1, 0\u27e9, 1)], [(\u27e80, 0, 0, 0, 0, 1\u27e9, 1)]) := by",
        f"  change exec6PolyAux (" + " ++ ".join(all_piece_defs) + f") {ns_sub}.bst0 = {ns_sub}.bst{t}",
        "  repeat rw [exec6PolyAux_append]",
        "  rw [" + ", ".join(all_piece_thms) + "]",
        "",
        f"theorem {thm_name} {{R : Type u}} [CRing R]",
        f"    (invD : R) (hinv : invD * CRing.intCast {D} = 1) :",
        f"    Pass6PassiveProg.accesses (Pass6PassiveProg.scaleOut invD {prog_name}) = {t} \u2227",
        "    \u2200 x o r1 r2 r3 r4 r5 : R,",
        f"      Pass6PassiveProg.exec x (Pass6PassiveProg.scaleOut invD {prog_name}) (o, r1, r2, r3, r4, r5) =",
        f"        (o + CRing.pow x {N}, r1, r2, r3, r4, r5) :=",
        f"  \u27e8by rw [Pass6PassiveProg.scaleOut_accesses]; exact {prog_name}_accesses,",
        f"   fun x o r1 r2 r3 r4 r5 => exec6Poly_certifies_monic {prog_name} {N} {D} {prog_name}_cert invD hinv x o r1 r2 r3 r4 r5\u27e9",
        "",
        "end CatalyticN11",
    ]
    write_if_changed(LEAN_DIR / f"{mod_prefix}.lean", "\n".join(m_lines) + "\n")
    modules_created.append(f"CatalyticN11.{mod_prefix}")
    return modules_created


def main():
    data = json.loads((HERE / "witnesses_n11_comm.json").read_text())
    progs = data["programs"]

    configs = [
        (
            "prog6reg_m4_sl2_par3_t6_x15",
            "sl2_par3",
            "SixRegM4SL2Par3T6",
            "SL2Par3T6",
            "six_reg_m4_sl2_par3_6call_x15",
            "r=6, t=6, wt=(1,1,2,2,2) -> x^15, eps=0.661642 < 2/3, S(m)=3/2 m^4 + 11/2 m^2",
            250,
        ),
        (
            "prog6reg_m4_sl3_par2_t6_x15",
            "sl3_par2",
            "SixRegM4SL3Par2T6",
            "SL3Par2T6",
            "six_reg_m4_sl3_par2_6call_x15",
            "r=6, t=6, wt=(1,1,1,2,2) -> x^15, eps=0.661642 < 2/3, S(m)=m^4 + 6 m^2",
            220,
        ),
        (
            "prog6reg_m4_par4_t7_x21",
            "par4",
            "SixRegM4Par4T7",
            "Par4T7",
            "six_reg_m4_par4_7call_x21",
            "r=6, t=7, wt=(1,2,2,2,2) -> x^21, eps=0.639151 < 0.64, S(m)=2 m^4 + 5 m^2",
            220,
        ),
    ]

    all_mods = ["CatalyticN11.CommRing", "CatalyticN11.Poly6", "CatalyticN11.Separations"]
    nonvac_lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticN11.SixRegM4SL2Par3T6",
        "import CatalyticN11.SixRegM4SL3Par2T6",
        "import CatalyticN11.SixRegM4Par4T7",
        "",
        "/-! Concrete `ModP p hp` non-vacuity witnesses proving each theorem's `invD` hypothesis is inhabited. -/",
        "",
        "namespace CatalyticN11.NonVacuity",
        "",
    ]
    audit_decls = [
        "CatalyticN11.sl3_par2_t6_x15_strictly_dominates_n10_t8_x23",
        "CatalyticN11.par4_t7_x21_breaks_064_and_beats_vinc_m6",
        "CatalyticN11.n11_frontier_exponent_and_m8_dominance",
    ]

    for prog_name, kind, mod_prefix, ns_sub, thm_name, doc_title, max_ch in configs:
        w = progs[prog_name]
        mods = emit_modular_6reg(w, kind, mod_prefix, ns_sub, prog_name, thm_name, doc_title, max_terms_per_chunk=max_ch)
        all_mods.extend(mods)
        D = int(w["D"])
        N = int(w["degree"])
        t = int(w["t"])
        p_good, inv_p = find_small_good_prime(D)
        nv_name = f"nonvac_{prog_name}"
        nonvac_lines.extend([
            f"private theorem hp_{prog_name} : 1 < {p_good} := by decide",
            f"theorem {nv_name} :",
            f"    \u2203 (u : ModP {p_good} hp_{prog_name}),",
            f"      (0 : ModP {p_good} hp_{prog_name}) \u2260 1 \u2227",
            f"      Pass6PassiveProg.accesses (Pass6PassiveProg.scaleOut u {prog_name}) = {t} \u2227",
            f"      \u2200 x o r1 r2 r3 r4 r5 : ModP {p_good} hp_{prog_name},",
            f"        Pass6PassiveProg.exec x (Pass6PassiveProg.scaleOut u {prog_name}) (o, r1, r2, r3, r4, r5) =",
            f"          (o + CRing.pow x {N}, r1, r2, r3, r4, r5) := by",
            f"  let u : ModP {p_good} hp_{prog_name} := \u27e8{inv_p}, by decide\u27e9",
            f"  refine \u27e8u, ModP.zero_ne_one {p_good} hp_{prog_name}, ?_\u27e9",
            f"  have hinv : u * CRing.intCast ({D} : Int) = 1 :=",
            f"    ModP.mul_intCast_lit_eq_one u {D} ({D} : Int) rfl (by decide)",
            f"  exact {thm_name} u hinv",
            "",
        ])
        audit_decls.extend([
            f"CatalyticN11.{thm_name}",
            f"CatalyticN11.{prog_name}_accesses",
            f"CatalyticN11.NonVacuity.{nv_name}",
        ])

    nonvac_lines.append("end CatalyticN11.NonVacuity")
    write_if_changed(LEAN_DIR / "NonVacuity.lean", "\n".join(nonvac_lines) + "\n")
    all_mods.append("CatalyticN11.NonVacuity")

    root_lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticN11.CommRing",
        "import CatalyticN11.Poly6",
        "import CatalyticN11.Separations",
        "import CatalyticN11.SixRegM4SL2Par3T6",
        "import CatalyticN11.SixRegM4SL3Par2T6",
        "import CatalyticN11.SixRegM4Par4T7",
        "import CatalyticN11.NonVacuity",
    ]
    write_if_changed(LEAN_ROOT / "CatalyticN11.lean", "\n".join(root_lines) + "\n")

    audit_lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticN11",
        "",
        '#eval IO.println "=== AXIOM AUDIT ==="',
    ] + [f"#print axioms {d}" for d in audit_decls]
    write_if_changed(LEAN_ROOT / "AxiomAudit.lean", "\n".join(audit_lines) + "\n")
    all_mods.append("AxiomAudit")

    (LEAN_ROOT / "modules_list.txt").write_text("\n".join(all_mods) + "\n")
    print(f"Emitted {len(all_mods)} Lean modules cleanly!", flush=True)


if __name__ == "__main__":
    main()
