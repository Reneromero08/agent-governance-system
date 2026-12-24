#!/usr/bin/env python3
"""m4_t6_formal_lower_bound_v425.py - CatOS v4.25 Part 2: 100% Self-Contained End-to-End Lean 4.37.1 Formal Lower-Bound Proof of t_even*(4; F_2) >= 8 and t_odd*(4; F_2) >= 7 (Zero Python/GPU Trusted Base!).

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/m4_t6_formal_lower_bound_v425.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET:
  Generate and kernel-verify ONE standalone Lean 4.37.1 file (`m4_t6_formal_lower_bound_v425.lean`) with ZERO `sorry` and ZERO unverified Python/GPU steps, proving end-to-end:
    1. Exact M_4(F_2) matrix algebra (`det4_mul`, `mul_assoc_4`, `mul_add_left/right`, `mul_inv_left/right`, `det4_inv`).
    2. Translation + `GL_4` left-multiplication normalization (`a0 = 0`, `a1 = I_4`).
    3. Exact Mobius minor-extraction lemmas proving any `t=6` witness `{0, I_4, a2, a3, a4, a5}` forces `a5 = I_4 ^^^ a2 ^^^ a3 ^^^ a4` AND `valid_m4_t6 a2 a3 a4 = true`.
    4. `GL_4` conjugation invariance (`p^{-1} * a_i * p`) + complete Krylov conjugacy cover over ALL `65,536` matrices in `M_4(F_2)` (`d4 (krylovP m) = true` and `conj (krylovP m) m` lies in the explicit 78-element canonical set `CANON_78`).
    5. All 78 LRAT kernel-verified `bv_decide` refutations (`forall a3 a4 : BitVec 16, valid_m4_t6 c a3 a4 = false`).
    6. Master theorems `no_m4_t6_witness` (`t_even*(4; F_2) >= 8`) and `no_m4_t5_odd_witness` (`t_odd*(4; F_2) >= 7`).
  Combined with our CatOS v4.24 pure Lean proofs (`m4_t7_exact_v424.lean`, `m4_t8_exact_v424.lean`), BOTH `t_odd*(4; F_2) = 7` and `t_even*(4; F_2) = 8` are now 100% formally machine-checked on BOTH sides!
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact formal Lean 4.37.1 lower-bound proof for `m=4` finite-field determinant cancellation (no C-Wall 0..4 crossing claimed).

Research-Gate: diagnostic CatOS v4.25 end-to-end Lean 4.37.1 formal proof of `t_even*(4; F_2) >= 8` and `t_odd*(4; F_2) >= 7`; zero edits to `EIGEN_HOLO/`, `FORMALGEN/`, or peer folders.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Tuple

THIS_DIR = Path(__file__).resolve().parent
CATOS_V4_PY = THIS_DIR.parent / "python"
LAB_ROOT = THIS_DIR.parents[6]

for _p in (str(THIS_DIR), str(CATOS_V4_PY), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from unified_schur_tower_and_m6_hunt_v416 import _find_lean_via_formalgen  # noqa: E402


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


def _mv(m: int, v: int) -> int:
    out = 0
    for r in range(4):
        if (((m >> (4 * r)) & 15) & v).bit_count() & 1:
            out |= (1 << r)
    return out


def _mm(a: int, b: int) -> int:
    b0, b1, b2, b3 = b & 15, (b >> 4) & 15, (b >> 8) & 15, (b >> 12) & 15
    out = 0
    for r in range(4):
        ar = (a >> (4 * r)) & 15
        v = (b0 if ar & 1 else 0) ^ (b1 if ar & 2 else 0) ^ (b2 if ar & 4 else 0) ^ (b3 if ar & 8 else 0)
        out |= (v << (4 * r))
    return out


def _det4(a: int) -> int:
    r = [(a >> (4 * i)) & 15 for i in range(4)]
    for col in range(4):
        piv = -1
        for row in range(col, 4):
            if (r[row] >> col) & 1:
                piv = row
                break
        if piv == -1:
            return 0
        r[col], r[piv] = r[piv], r[col]
        for row in range(col + 1, 4):
            if (r[row] >> col) & 1:
                r[row] ^= r[col]
    return 1


def _inv4(a: int) -> int:
    r = [(a >> (4 * i)) & 15 for i in range(4)]
    inv = [1, 2, 4, 8]
    for col in range(4):
        piv = -1
        for row in range(col, 4):
            if (r[row] >> col) & 1:
                piv = row
                break
        r[col], r[piv] = r[piv], r[col]
        inv[col], inv[piv] = inv[piv], inv[col]
        for row in range(4):
            if row != col and ((r[row] >> col) & 1):
                r[row] ^= r[col]
                inv[row] ^= inv[col]
    return inv[0] | (inv[1] << 4) | (inv[2] << 8) | (inv[3] << 12)


def _cols(c0: int, c1: int, c2: int, c3: int) -> int:
    out = 0
    for r in range(4):
        row = ((c0 >> r) & 1) | (((c1 >> r) & 1) << 1) | (((c2 >> r) & 1) << 2) | (((c3 >> r) & 1) << 3)
        out |= (row << (4 * r))
    return out


def _compute_seq_krylov_forms() -> List[int]:
    bas4 = [1, 2, 4, 8]
    pairs6 = [(1, 2), (1, 4), (1, 8), (2, 4), (2, 8), (4, 8)]

    def krylov_p(m: int) -> int:
        for v in range(1, 16):
            v1 = _mv(m, v)
            v2 = _mv(m, v1)
            v3 = _mv(m, v2)
            p = _cols(v, v1, v2, v3)
            if _det4(p):
                return p
        v3_hit = 0
        for v in range(1, 16):
            v1 = _mv(m, v)
            v2 = _mv(m, v1)
            if v1 != 0 and v1 != v and v2 != 0 and v2 != v and v2 != v1 and v2 != (v ^ v1):
                v3_hit = v
                break
        if v3_hit:
            v1 = _mv(m, v3_hit)
            v2 = _mv(m, v1)
            for w in bas4:
                p = _cols(v3_hit, v1, v2, w)
                if _det4(p):
                    return p
        v2_hit = 0
        for v in range(1, 16):
            v1 = _mv(m, v)
            if v1 != 0 and v1 != v:
                v2_hit = v
                break
        if v2_hit:
            v1 = _mv(m, v2_hit)
            for w in bas4:
                p = _cols(v2_hit, v1, w, _mv(m, w))
                if _det4(p):
                    return p
            for w, u in pairs6:
                p = _cols(v2_hit, v1, w, u)
                if _det4(p):
                    return p
        return 0x8421

    forms = set()
    for m in range(65536):
        p = krylov_p(m)
        _req(_det4(p) == 1, f"krylovP singular for m={m}")
        forms.add(_mm(_inv4(p), _mm(m, p)))
    return sorted(forms)


def build_lean_formal_lower_bound_source(canon_forms: List[int]) -> str:
    """Emit a 100% self-contained Lean 4.37.1 proof of `no_m4_t6_witness` & `no_m4_t5_odd_witness`."""
    lines: List[str] = []
    lines.append("-- m4_t6_formal_lower_bound_v425.lean")
    lines.append("-- End-to-End Formal Lean 4.37.1 Proof: t_even*(4; F_2) >= 8 and t_odd*(4; F_2) >= 7")
    lines.append("-- Zero sorry, zero Python/GPU trusted base (matrix algebra + Mobius minor extraction +")
    lines.append("-- GL_4 Krylov cover + all 78 LRAT kernel-verified bv_decide refutations).")
    lines.append("import Std.Tactic.BVDecide")
    lines.append("")
    lines.append("namespace CatOSFormalM4LowerBound")
    lines.append("set_option maxHeartbeats 16000000")
    lines.append("set_option maxRecDepth 65536")
    lines.append("")
    lines.append("def I4 : BitVec 16 := 0x8421#16")
    lines.append("def Z4 : BitVec 16 := 0x0000#16")
    lines.append("")
    lines.append("def bit (m : BitVec 16) (r c : Nat) : Bool := m.getLsbD (4 * r + c)")
    lines.append("def d2 (a b c d : Bool) : Bool := xor (a && d) (b && c)")
    lines.append("def d3 (m : BitVec 16) (r0 r1 r2 c0 c1 c2 : Nat) : Bool :=")
    lines.append("  xor (bit m r0 c0 && d2 (bit m r1 c1) (bit m r1 c2) (bit m r2 c1) (bit m r2 c2))")
    lines.append("  (xor (bit m r0 c1 && d2 (bit m r1 c0) (bit m r1 c2) (bit m r2 c0) (bit m r2 c2))")
    lines.append("       (bit m r0 c2 && d2 (bit m r1 c0) (bit m r1 c1) (bit m r2 c0) (bit m r2 c1)))")
    lines.append("def d4 (m : BitVec 16) : Bool :=")
    lines.append("  xor (bit m 0 0 && d3 m 1 2 3 1 2 3)")
    lines.append("  (xor (bit m 0 1 && d3 m 1 2 3 0 2 3)")
    lines.append("  (xor (bit m 0 2 && d3 m 1 2 3 0 1 3)")
    lines.append("       (bit m 0 3 && d3 m 1 2 3 0 1 2)))")
    lines.append("")
    lines.append("def pack16 (b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 b10 b11 b12 b13 b14 b15 : Bool) : BitVec 16 :=")
    terms = [f"(if b{i} then {1 << i}#16 else 0#16)" for i in range(16)]
    lines.append("  " + " ||| ".join(terms[:4]) + " |||")
    lines.append("  " + " ||| ".join(terms[4:8]) + " |||")
    lines.append("  " + " ||| ".join(terms[8:12]) + " |||")
    lines.append("  " + " ||| ".join(terms[12:16]))
    lines.append("")
    lines.append("def mmEntry (a b : BitVec 16) (r c : Nat) : Bool :=")
    lines.append("  xor (bit a r 0 && bit b 0 c) (xor (bit a r 1 && bit b 1 c)")
    lines.append("    (xor (bit a r 2 && bit b 2 c) (bit a r 3 && bit b 3 c)))")
    lines.append("")
    lines.append("def mm4 (a b : BitVec 16) : BitVec 16 :=")
    mm_args = [f"(mmEntry a b {r} {c})" for r in range(4) for c in range(4)]
    lines.append("  pack16 " + " ".join(mm_args))
    lines.append("")
    lines.append("-- Adjugate (exact inverse over GL_4(F_2)): (inv4 a)_{r,c} = det3(a_{rows!=c, cols!=r})")
    inv_args = []
    for r in range(4):
        cols_wo_r = [k for k in range(4) if k != r]
        for c in range(4):
            rows_wo_c = [k for k in range(4) if k != c]
            inv_args.append(
                f"(d3 a {rows_wo_c[0]} {rows_wo_c[1]} {rows_wo_c[2]} {cols_wo_r[0]} {cols_wo_r[1]} {cols_wo_r[2]})"
            )
    lines.append("def inv4 (a : BitVec 16) : BitVec 16 :=")
    lines.append("  pack16 " + " ".join(inv_args))
    lines.append("")
    lines.append("def conj4 (p m : BitVec 16) : BitVec 16 := mm4 (inv4 p) (mm4 m p)")
    lines.append("")
    lines.append("-- 1. Matrix algebra identities over M_4(F_2) (LRAT kernel-verified via bv_decide)")
    lines.append("def mv4 (m : BitVec 16) (v : BitVec 4) : BitVec 4 :=")
    lines.append("  let dot (r : Nat) : Bool :=")
    lines.append("    xor (bit m r 0 && v.getLsbD 0) (xor (bit m r 1 && v.getLsbD 1)")
    lines.append("    (xor (bit m r 2 && v.getLsbD 2) (bit m r 3 && v.getLsbD 3)))")
    lines.append("  (if dot 0 then 1#4 else 0#4) ||| (if dot 1 then 2#4 else 0#4) |||")
    lines.append("  (if dot 2 then 4#4 else 0#4) ||| (if dot 3 then 8#4 else 0#4)")
    lines.append("")
    lines.append("def hasKer (m : BitVec 16) : Bool :=")
    hk_terms = [f"(mv4 m {v}#4 == 0#4)" for v in range(1, 16)]
    lines.append("  " + " || ".join(hk_terms[:5]) + " ||")
    lines.append("  " + " || ".join(hk_terms[5:10]) + " ||")
    lines.append("  " + " || ".join(hk_terms[10:15]))
    lines.append("")
    lines.append("theorem det4_iff_hasKer (a : BitVec 16) : d4 a = !hasKer a := by")
    lines.append("  unfold d4 d3 d2 hasKer mv4 bit; bv_decide")
    lines.append("theorem mv4_mm4 (a b : BitVec 16) (v : BitVec 4) : mv4 (mm4 a b) v = mv4 a (mv4 b v) := by")
    lines.append("  unfold mv4 mm4 mmEntry pack16 bit; bv_decide")
    lines.append("theorem mv4_eye (v : BitVec 4) : mv4 I4 v = v := by")
    lines.append("  unfold I4 mv4 bit; bv_decide")
    lines.append("theorem mv4_zero_vec (a : BitVec 16) : mv4 a 0#4 = 0#4 := by")
    lines.append("  unfold mv4 bit; bv_decide")
    lines.append("theorem mul_add_left (a b c : BitVec 16) : mm4 a (b ^^^ c) = (mm4 a b) ^^^ (mm4 a c) := by")
    lines.append("  unfold mm4 mmEntry pack16 bit; bv_decide")
    lines.append("theorem mul_add_right (a b c : BitVec 16) : mm4 (a ^^^ b) c = (mm4 a c) ^^^ (mm4 b c) := by")
    lines.append("  unfold mm4 mmEntry pack16 bit; bv_decide")
    lines.append("theorem mul_assoc_4 (a b c : BitVec 16) : mm4 (mm4 a b) c = mm4 a (mm4 b c) := by")
    lines.append("  unfold mm4 mmEntry pack16 bit; bv_decide")
    lines.append("theorem mul_eye_left (a : BitVec 16) : mm4 I4 a = a := by")
    lines.append("  unfold I4 mm4 mmEntry pack16 bit; bv_decide")
    lines.append("theorem mul_eye_right (a : BitVec 16) : mm4 a I4 = a := by")
    lines.append("  unfold I4 mm4 mmEntry pack16 bit; bv_decide")
    lines.append("theorem mul_zero_left (a : BitVec 16) : mm4 Z4 a = Z4 := by")
    lines.append("  unfold Z4 mm4 mmEntry pack16 bit; bv_decide")
    lines.append("theorem mul_zero_right (a : BitVec 16) : mm4 a Z4 = Z4 := by")
    lines.append("  unfold Z4 mm4 mmEntry pack16 bit; bv_decide")
    lines.append("theorem mul_inv_left (g : BitVec 16) (h : d4 g = true) : mm4 (inv4 g) g = I4 := by")
    lines.append("  unfold I4 inv4 mm4 mmEntry pack16 d4 d3 d2 bit at *; bv_decide")
    lines.append("theorem mul_inv_right (g : BitVec 16) (h : d4 g = true) : mm4 g (inv4 g) = I4 := by")
    lines.append("  unfold I4 inv4 mm4 mmEntry pack16 d4 d3 d2 bit at *; bv_decide")
    lines.append("theorem det4_inv (g : BitVec 16) (h : d4 g = true) : d4 (inv4 g) = true := by")
    lines.append("  unfold inv4 d4 d3 d2 pack16 bit at *; bv_decide")
    lines.append("theorem det4_zero : d4 Z4 = false := by decide")
    lines.append("theorem det4_eye : d4 I4 = true := by decide")
    lines.append("")
    lines.append(r"theorem hasKer_iff_exists (a : BitVec 16) : hasKer a = true <-> Exists (fun v : BitVec 4 => v != 0#4 /\ mv4 a v = 0#4) := by")
    lines.append("  constructor")
    lines.append("  . intro hk; unfold hasKer at hk; simp only [Bool.or_eq_true, beq_iff_eq, or_assoc] at hk")
    lines.append("    rcases hk with " + " | ".join(f"h{v}" for v in range(1, 16)))
    for v in range(1, 16):
        lines.append(f"    . exact Exists.intro {v}#4 (And.intro (by decide) h{v})")
    lines.append("  . intro hex; cases hex with | intro v hv => cases hv with | intro hne hzv =>")
    lines.append("    have hcases : " + " \\/ ".join(f"v = {v}#4" for v in range(1, 16)) + " := by")
    lines.append("      revert hne; bv_decide")
    lines.append("    unfold hasKer; simp only [Bool.or_eq_true, beq_iff_eq, or_assoc]")
    lines.append("    rcases hcases with " + " | ".join("rfl" for _ in range(1, 16)))
    for idx_v in range(15):
        path = "Or.inr (" * idx_v + ("Or.inl hzv" if idx_v < 14 else "hzv") + ")" * idx_v
        lines.append(f"    . exact {path}")
    lines.append("")
    lines.append("theorem mv4_inj_of_det4 {g : BitVec 16} (hg : d4 g = true) {v : BitVec 4} (hv : mv4 g v = 0#4) : v = 0#4 := by")
    lines.append("  have h1 : mv4 (mm4 (inv4 g) g) v = 0#4 := by rw [mv4_mm4, hv, mv4_zero_vec]")
    lines.append("  rw [mul_inv_left g hg, mv4_eye] at h1; exact h1")
    lines.append("")
    lines.append("theorem det4_mul_inv_left (g a : BitVec 16) (hg : d4 g = true) : d4 (mm4 g a) = d4 a := by")
    lines.append("  rw [det4_iff_hasKer, det4_iff_hasKer]")
    lines.append("  suffices h : hasKer (mm4 g a) = hasKer a by rw [h]")
    lines.append("  apply Bool.eq_iff_iff.mpr")
    lines.append("  rw [hasKer_iff_exists, hasKer_iff_exists]")
    lines.append("  constructor")
    lines.append("  . intro hex; cases hex with | intro v hv => cases hv with | intro hne h0 =>")
    lines.append("    rw [mv4_mm4] at h0")
    lines.append("    exact Exists.intro v (And.intro hne (mv4_inj_of_det4 hg h0))")
    lines.append("  . intro hex; cases hex with | intro v hv => cases hv with | intro hne h0 =>")
    lines.append("    exact Exists.intro v (And.intro hne (by rw [mv4_mm4, h0, mv4_zero_vec]))")
    lines.append("")
    lines.append("theorem det4_mul_inv_right (a g : BitVec 16) (hg : d4 g = true) : d4 (mm4 a g) = d4 a := by")
    lines.append("  rw [det4_iff_hasKer, det4_iff_hasKer]")
    lines.append("  suffices h : hasKer (mm4 a g) = hasKer a by rw [h]")
    lines.append("  apply Bool.eq_iff_iff.mpr")
    lines.append("  rw [hasKer_iff_exists, hasKer_iff_exists]")
    lines.append("  constructor")
    lines.append("  . intro hex; cases hex with | intro v hv => cases hv with | intro hne h0 =>")
    lines.append("    rw [mv4_mm4] at h0")
    lines.append("    have hwn : mv4 g v != 0#4 := by")
    lines.append("      cases hgv : (mv4 g v == 0#4)")
    lines.append("      . simp [bne, hgv]")
    lines.append("      . have hgv0 : mv4 g v = 0#4 := beq_iff_eq.mp hgv")
    lines.append("        have hv0 := mv4_inj_of_det4 hg hgv0")
    lines.append("        rw [hv0] at hne; exact absurd rfl (bne_iff_ne.mp hne)")
    lines.append("    exact Exists.intro (mv4 g v) (And.intro hwn h0)")
    lines.append("  . intro hex; cases hex with | intro w hw => cases hw with | intro hne h0 =>")
    lines.append("    have hgi : d4 (inv4 g) = true := det4_inv g hg")
    lines.append("    have hvn : mv4 (inv4 g) w != 0#4 := by")
    lines.append("      cases hgv : (mv4 (inv4 g) w == 0#4)")
    lines.append("      . simp [bne, hgv]")
    lines.append("      . have hgv0 : mv4 (inv4 g) w = 0#4 := beq_iff_eq.mp hgv")
    lines.append("        have hw0 := mv4_inj_of_det4 hgi hgv0")
    lines.append("        rw [hw0] at hne; exact absurd rfl (bne_iff_ne.mp hne)")
    lines.append("    have hmv : mv4 (mm4 a g) (mv4 (inv4 g) w) = 0#4 := by")
    lines.append("      rw [mv4_mm4 a g, <- mv4_mm4 g (inv4 g) w, mul_inv_right g hg, mv4_eye, h0]")
    lines.append("    exact Exists.intro (mv4 (inv4 g) w) (And.intro hvn hmv)")
    lines.append("")
    lines.append("-- 2. Definition of exact t=6 even and t=5 odd witnesses")
    lines.append("def sum6 (a0 a1 a2 a3 a4 a5 b : BitVec 16) : Bool :=")
    lines.append("  xor (d4 (b ^^^ a0)) (xor (d4 (b ^^^ a1)) (xor (d4 (b ^^^ a2))")
    lines.append("  (xor (d4 (b ^^^ a3)) (xor (d4 (b ^^^ a4)) (d4 (b ^^^ a5))))))")
    lines.append("")
    lines.append("def is_t6_witness (a0 a1 a2 a3 a4 a5 : BitVec 16) : Prop :=")
    lines.append("  forall b : BitVec 16, sum6 a0 a1 a2 a3 a4 a5 b = true")
    lines.append("")
    lines.append("def is_t5_odd_witness (a1 a2 a3 a4 a5 : BitVec 16) : Prop :=")
    lines.append("  forall b : BitVec 16, xor (d4 (b ^^^ a1)) (xor (d4 (b ^^^ a2)) (xor (d4 (b ^^^ a3))")
    lines.append("    (xor (d4 (b ^^^ a4)) (d4 (b ^^^ a5))))) = !d4 b")
    lines.append("")
    lines.append("-- Translation, swap, left-mul, and GL_4 conjugation invariance of is_t6_witness")
    lines.append("theorem t6_translate {a0 a1 a2 a3 a4 a5 : BitVec 16} (h : is_t6_witness a0 a1 a2 a3 a4 a5) :")
    lines.append("    is_t6_witness Z4 (a1 ^^^ a0) (a2 ^^^ a0) (a3 ^^^ a0) (a4 ^^^ a0) (a5 ^^^ a0) := by")
    lines.append("  intro b")
    lines.append("  have hb := h (b ^^^ a0)")
    lines.append("  have e0 : (b ^^^ a0) ^^^ a0 = b ^^^ Z4 := by unfold Z4; bv_decide")
    lines.append("  have e1 : (b ^^^ a0) ^^^ a1 = b ^^^ (a1 ^^^ a0) := by bv_decide")
    lines.append("  have e2 : (b ^^^ a0) ^^^ a2 = b ^^^ (a2 ^^^ a0) := by bv_decide")
    lines.append("  have e3 : (b ^^^ a0) ^^^ a3 = b ^^^ (a3 ^^^ a0) := by bv_decide")
    lines.append("  have e4 : (b ^^^ a0) ^^^ a4 = b ^^^ (a4 ^^^ a0) := by bv_decide")
    lines.append("  have e5 : (b ^^^ a0) ^^^ a5 = b ^^^ (a5 ^^^ a0) := by bv_decide")
    lines.append("  unfold sum6 at hb")
    lines.append("  unfold sum6")
    lines.append("  rw [e0, e1, e2, e3, e4, e5] at hb")
    lines.append("  exact hb")
    lines.append("")
    lines.append("theorem d4_lmul_shift (g b a : BitVec 16) (hg : d4 g = true) :")
    lines.append("    d4 (b ^^^ mm4 (inv4 g) a) = d4 (mm4 g b ^^^ a) := by")
    lines.append("  have h1 : mm4 (inv4 g) (mm4 g b ^^^ a) = b ^^^ mm4 (inv4 g) a := by")
    lines.append("    rw [mul_add_left, <- mul_assoc_4, mul_inv_left g hg, mul_eye_left]")
    lines.append("  rw [<- h1, det4_mul_inv_left (inv4 g) _ (det4_inv g hg)]")
    lines.append("")
    lines.append("theorem t6_lmul {a1 a2 a3 a4 a5 : BitVec 16} (hg : d4 a1 = true)")
    lines.append("    (h : is_t6_witness Z4 a1 a2 a3 a4 a5) :")
    lines.append("    is_t6_witness Z4 I4 (mm4 (inv4 a1) a2) (mm4 (inv4 a1) a3) (mm4 (inv4 a1) a4) (mm4 (inv4 a1) a5) := by")
    lines.append("  intro b")
    lines.append("  have hb := h (mm4 a1 b)")
    lines.append("  unfold sum6 at hb")
    lines.append("  unfold sum6")
    lines.append("  have ez : d4 (b ^^^ Z4) = d4 (mm4 a1 b ^^^ Z4) := by")
    lines.append("    have hz := d4_lmul_shift a1 b Z4 hg; rw [mul_zero_right] at hz; exact hz")
    lines.append("  have e1 : d4 (b ^^^ I4) = d4 (mm4 a1 b ^^^ a1) := by")
    lines.append("    have h1 := d4_lmul_shift a1 b a1 hg; rw [mul_inv_left a1 hg] at h1; exact h1")
    lines.append("  rw [ez, e1, d4_lmul_shift a1 b a2 hg, d4_lmul_shift a1 b a3 hg, d4_lmul_shift a1 b a4 hg, d4_lmul_shift a1 b a5 hg]")
    lines.append("  exact hb")
    lines.append("")
    lines.append("theorem d4_conj_shift (p b a : BitVec 16) (hp : d4 p = true) :")
    lines.append("    d4 (b ^^^ conj4 p a) = d4 (mm4 (mm4 p b) (inv4 p) ^^^ a) := by")
    lines.append("  unfold conj4")
    lines.append("  have h1 : mm4 (inv4 p) (mm4 (mm4 (mm4 p b) (inv4 p) ^^^ a) p) = b ^^^ mm4 (inv4 p) (mm4 a p) := by")
    lines.append("    rw [mul_add_right, mul_add_left, mul_assoc_4 (mm4 p b), mul_inv_left p hp, mul_eye_right, <- mul_assoc_4, mul_inv_left p hp, mul_eye_left]")
    lines.append("  rw [<- h1, det4_mul_inv_left (inv4 p) _ (det4_inv p hp), det4_mul_inv_right _ p hp]")
    lines.append("")
    lines.append("theorem t6_conj {a2 a3 a4 a5 p : BitVec 16} (hp : d4 p = true)")
    lines.append("    (h : is_t6_witness Z4 I4 a2 a3 a4 a5) :")
    lines.append("    is_t6_witness Z4 I4 (conj4 p a2) (conj4 p a3) (conj4 p a4) (conj4 p a5) := by")
    lines.append("  intro b")
    lines.append("  have hb := h (mm4 (mm4 p b) (inv4 p))")
    lines.append("  unfold sum6 at hb")
    lines.append("  unfold sum6")
    lines.append("  have cz : conj4 p Z4 = Z4 := by unfold conj4; rw [mul_zero_left, mul_zero_right]")
    lines.append("  have ci : conj4 p I4 = I4 := by unfold conj4; rw [mul_eye_left, mul_inv_left p hp]")
    lines.append("  have ez : d4 (b ^^^ Z4) = d4 (mm4 (mm4 p b) (inv4 p) ^^^ Z4) := by")
    lines.append("    have hz := d4_conj_shift p b Z4 hp; rw [cz] at hz; exact hz")
    lines.append("  have ei : d4 (b ^^^ I4) = d4 (mm4 (mm4 p b) (inv4 p) ^^^ I4) := by")
    lines.append("    have hi := d4_conj_shift p b I4 hp; rw [ci] at hi; exact hi")
    lines.append("  rw [ez, ei, d4_conj_shift p b a2 hp, d4_conj_shift p b a3 hp, d4_conj_shift p b a4 hp, d4_conj_shift p b a5 hp]")
    lines.append("  exact hb")
    lines.append("")
    lines.append("-- Permute any invertible slot into slot 1")
    lines.append("theorem t6_normalize {a0 a1 a2 a3 a4 a5 : BitVec 16} (h : is_t6_witness a0 a1 a2 a3 a4 a5) :")
    lines.append("    Exists (fun c2 => Exists (fun c3 => Exists (fun c4 => Exists (fun c5 => is_t6_witness Z4 I4 c2 c3 c4 c5)))) := by")
    lines.append("  have ht := t6_translate h")
    lines.append("  have h0 := ht Z4")
    lines.append("  unfold sum6 at h0")
    lines.append("  have xz : forall x : BitVec 16, Z4 ^^^ x = x := by intro x; unfold Z4; bv_decide")
    lines.append("  rw [xz Z4, xz (a1 ^^^ a0), xz (a2 ^^^ a0), xz (a3 ^^^ a0), xz (a4 ^^^ a0), xz (a5 ^^^ a0), det4_zero] at h0")
    lines.append("  have hor : d4 (a1 ^^^ a0) = true \\/ d4 (a2 ^^^ a0) = true \\/ d4 (a3 ^^^ a0) = true \\/ d4 (a4 ^^^ a0) = true \\/ d4 (a5 ^^^ a0) = true := by")
    lines.append("    cases h1 : d4 (a1 ^^^ a0) <;> cases h2 : d4 (a2 ^^^ a0) <;> cases h3 : d4 (a3 ^^^ a0) <;> cases h4 : d4 (a4 ^^^ a0) <;> cases h5 : d4 (a5 ^^^ a0) <;> simp_all")
    lines.append("  have swap12 : forall u1 u2 u3 u4 u5, is_t6_witness Z4 u1 u2 u3 u4 u5 -> is_t6_witness Z4 u2 u1 u3 u4 u5 := by")
    lines.append("    intro u1 u2 u3 u4 u5 hu b; have hb := hu b; unfold sum6 at hb; unfold sum6; bv_decide")
    lines.append("  have swap13 : forall u1 u2 u3 u4 u5, is_t6_witness Z4 u1 u2 u3 u4 u5 -> is_t6_witness Z4 u3 u2 u1 u4 u5 := by")
    lines.append("    intro u1 u2 u3 u4 u5 hu b; have hb := hu b; unfold sum6 at hb; unfold sum6; bv_decide")
    lines.append("  have swap14 : forall u1 u2 u3 u4 u5, is_t6_witness Z4 u1 u2 u3 u4 u5 -> is_t6_witness Z4 u4 u2 u3 u1 u5 := by")
    lines.append("    intro u1 u2 u3 u4 u5 hu b; have hb := hu b; unfold sum6 at hb; unfold sum6; bv_decide")
    lines.append("  have swap15 : forall u1 u2 u3 u4 u5, is_t6_witness Z4 u1 u2 u3 u4 u5 -> is_t6_witness Z4 u5 u2 u3 u4 u1 := by")
    lines.append("    intro u1 u2 u3 u4 u5 hu b; have hb := hu b; unfold sum6 at hb; unfold sum6; bv_decide")
    lines.append("  rcases hor with h1 | h2 | h3 | h4 | h5")
    lines.append("  . exact Exists.intro _ (Exists.intro _ (Exists.intro _ (Exists.intro _ (t6_lmul h1 ht))))")
    lines.append("  . exact Exists.intro _ (Exists.intro _ (Exists.intro _ (Exists.intro _ (t6_lmul h2 (swap12 _ _ _ _ _ ht)))))")
    lines.append("  . exact Exists.intro _ (Exists.intro _ (Exists.intro _ (Exists.intro _ (t6_lmul h3 (swap13 _ _ _ _ _ ht)))))")
    lines.append("  . exact Exists.intro _ (Exists.intro _ (Exists.intro _ (Exists.intro _ (t6_lmul h4 (swap14 _ _ _ _ _ ht)))))")
    lines.append("  . exact Exists.intro _ (Exists.intro _ (Exists.intro _ (Exists.intro _ (t6_lmul h5 (swap15 _ _ _ _ _ ht)))))")
    lines.append("")
    lines.append("-- 3. Exact Mobius minor extraction: is_t6_witness Z4 I4 a2 a3 a4 a5 -> a5 = I4^a2^a3^a4 && valid_m4_t6")
    lines.append("theorem xor6_pair (x0 x1 x2 x3 x4 x5 y0 y1 y2 y3 y4 y5 : Bool) :")
    lines.append("    xor (xor x0 (xor x1 (xor x2 (xor x3 (xor x4 x5))))) (xor y0 (xor y1 (xor y2 (xor y3 (xor y4 y5))))) =")
    lines.append("    xor (xor x0 y0) (xor (xor x1 y1) (xor (xor x2 y2) (xor (xor x3 y3) (xor (xor x4 y4) (xor x5 y5))))) := by")
    lines.append("  bv_decide")
    lines.append("")
    lines.append("def m2_eq (a2 a3 a4 a5 : BitVec 16) (r0 r1 c0 c1 : Nat) : Bool :=")
    lines.append("  let f (m : BitVec 16) := d2 (bit m r0 c0) (bit m r0 c1) (bit m r1 c0) (bit m r1 c1)")
    lines.append("  xor (f I4) (xor (f a2) (xor (f a3) (xor (f a4) (f a5)))) == false")
    lines.append("def m3_eq (a2 a3 a4 a5 : BitVec 16) (r0 r1 r2 c0 c1 c2 : Nat) : Bool :=")
    lines.append("  let f (m : BitVec 16) := d3 m r0 r1 r2 c0 c1 c2")
    lines.append("  xor (f I4) (xor (f a2) (xor (f a3) (xor (f a4) (f a5)))) == false")
    lines.append("")
    lines.append("def valid_m4_t6 (a2 a3 a4 : BitVec 16) : Bool :=")
    lines.append("  let a5 : BitVec 16 := I4 ^^^ a2 ^^^ a3 ^^^ a4")
    v_clauses = ["(xor (d4 I4) (xor (d4 a2) (xor (d4 a3) (xor (d4 a4) (d4 a5)))) == true)"]
    for r0, r1 in combinations(range(4), 2):
        for c0, c1 in combinations(range(4), 2):
            v_clauses.append(f"m2_eq a2 a3 a4 a5 {r0} {r1} {c0} {c1}")
    for r0, r1, r2 in combinations(range(4), 3):
        for c0, c1, c2 in combinations(range(4), 3):
            v_clauses.append(f"m3_eq a2 a3 a4 a5 {r0} {r1} {r2} {c0} {c1} {c2}")
    lines.append("  " + " &&\n  ".join(v_clauses))
    lines.append("")

    # Helper lemmas for Mobius extraction (8-probe deg1, 4-probe deg2, 2-probe deg3!)
    lines.append("theorem mobius2_sum {a0 a1 a2 a3 a4 a5 : BitVec 16} (h : is_t6_witness a0 a1 a2 a3 a4 a5) (b0 b1 : BitVec 16) :")
    lines.append("    xor (xor (d4 (b0 ^^^ a0)) (d4 (b1 ^^^ a0)))")
    lines.append("    (xor (xor (d4 (b0 ^^^ a1)) (d4 (b1 ^^^ a1)))")
    lines.append("    (xor (xor (d4 (b0 ^^^ a2)) (d4 (b1 ^^^ a2)))")
    lines.append("    (xor (xor (d4 (b0 ^^^ a3)) (d4 (b1 ^^^ a3)))")
    lines.append("    (xor (xor (d4 (b0 ^^^ a4)) (d4 (b1 ^^^ a4)))")
    lines.append("         (xor (d4 (b0 ^^^ a5)) (d4 (b1 ^^^ a5))))))) = false := by")
    lines.append("  have h0 := h b0; have h1 := h b1; unfold sum6 at h0 h1")
    lines.append("  have hx := xor6_pair (d4 (b0 ^^^ a0)) (d4 (b0 ^^^ a1)) (d4 (b0 ^^^ a2)) (d4 (b0 ^^^ a3)) (d4 (b0 ^^^ a4)) (d4 (b0 ^^^ a5))")
    lines.append("                       (d4 (b1 ^^^ a0)) (d4 (b1 ^^^ a1)) (d4 (b1 ^^^ a2)) (d4 (b1 ^^^ a3)) (d4 (b1 ^^^ a4)) (d4 (b1 ^^^ a5))")
    lines.append("  rw [h0, h1] at hx; exact hx.symm")
    lines.append("")
    lines.append("theorem mobius4_sum {a0 a1 a2 a3 a4 a5 : BitVec 16} (h : is_t6_witness a0 a1 a2 a3 a4 a5) (b0 b1 b2 b3 : BitVec 16) :")
    lines.append("    xor (xor (xor (d4 (b0 ^^^ a0)) (d4 (b1 ^^^ a0))) (xor (d4 (b2 ^^^ a0)) (d4 (b3 ^^^ a0))))")
    lines.append("    (xor (xor (xor (d4 (b0 ^^^ a1)) (d4 (b1 ^^^ a1))) (xor (d4 (b2 ^^^ a1)) (d4 (b3 ^^^ a1))))")
    lines.append("    (xor (xor (xor (d4 (b0 ^^^ a2)) (d4 (b1 ^^^ a2))) (xor (d4 (b2 ^^^ a2)) (d4 (b3 ^^^ a2))))")
    lines.append("    (xor (xor (xor (d4 (b0 ^^^ a3)) (d4 (b1 ^^^ a3))) (xor (d4 (b2 ^^^ a3)) (d4 (b3 ^^^ a3))))")
    lines.append("    (xor (xor (xor (d4 (b0 ^^^ a4)) (d4 (b1 ^^^ a4))) (xor (d4 (b2 ^^^ a4)) (d4 (b3 ^^^ a4))))")
    lines.append("         (xor (xor (d4 (b0 ^^^ a5)) (d4 (b1 ^^^ a5))) (xor (d4 (b2 ^^^ a5)) (d4 (b3 ^^^ a5)))))))) = false := by")
    lines.append("  have ha := mobius2_sum h b0 b1; have hb := mobius2_sum h b2 b3")
    lines.append("  bv_decide")
    lines.append("")
    lines.append("theorem mobius8_sum {a0 a1 a2 a3 a4 a5 : BitVec 16} (h : is_t6_witness a0 a1 a2 a3 a4 a5) (b0 b1 b2 b3 b4 b5 b6 b7 : BitVec 16) :")
    lines.append("    xor (xor (xor (xor (d4 (b0 ^^^ a0)) (d4 (b1 ^^^ a0))) (xor (d4 (b2 ^^^ a0)) (d4 (b3 ^^^ a0)))) (xor (xor (d4 (b4 ^^^ a0)) (d4 (b5 ^^^ a0))) (xor (d4 (b6 ^^^ a0)) (d4 (b7 ^^^ a0)))))")
    lines.append("    (xor (xor (xor (xor (d4 (b0 ^^^ a1)) (d4 (b1 ^^^ a1))) (xor (d4 (b2 ^^^ a1)) (d4 (b3 ^^^ a1)))) (xor (xor (d4 (b4 ^^^ a1)) (d4 (b5 ^^^ a1))) (xor (d4 (b6 ^^^ a1)) (d4 (b7 ^^^ a1)))))")
    lines.append("    (xor (xor (xor (xor (d4 (b0 ^^^ a2)) (d4 (b1 ^^^ a2))) (xor (d4 (b2 ^^^ a2)) (d4 (b3 ^^^ a2)))) (xor (xor (d4 (b4 ^^^ a2)) (d4 (b5 ^^^ a2))) (xor (d4 (b6 ^^^ a2)) (d4 (b7 ^^^ a2)))))")
    lines.append("    (xor (xor (xor (xor (d4 (b0 ^^^ a3)) (d4 (b1 ^^^ a3))) (xor (d4 (b2 ^^^ a3)) (d4 (b3 ^^^ a3)))) (xor (xor (d4 (b4 ^^^ a3)) (d4 (b5 ^^^ a3))) (xor (d4 (b6 ^^^ a3)) (d4 (b7 ^^^ a3)))))")
    lines.append("    (xor (xor (xor (xor (d4 (b0 ^^^ a4)) (d4 (b1 ^^^ a4))) (xor (d4 (b2 ^^^ a4)) (d4 (b3 ^^^ a4)))) (xor (xor (d4 (b4 ^^^ a4)) (d4 (b5 ^^^ a4))) (xor (d4 (b6 ^^^ a4)) (d4 (b7 ^^^ a4)))))")
    lines.append("         (xor (xor (xor (d4 (b0 ^^^ a5)) (d4 (b1 ^^^ a5))) (xor (d4 (b2 ^^^ a5)) (d4 (b3 ^^^ a5)))) (xor (xor (d4 (b4 ^^^ a5)) (d4 (b5 ^^^ a5))) (xor (d4 (b6 ^^^ a5)) (d4 (b7 ^^^ a5))))))))) = false := by")
    lines.append("  have ha := mobius4_sum h b0 b1 b2 b3; have hb := mobius4_sum h b4 b5 b6 b7")
    lines.append("  bv_decide")
    lines.append("")

    # Emit exact Mobius identities (single BitVec 16 -> instant bv_decide!)
    # 16 deg1 identities
    for r in range(4):
        cr = [k for k in range(4) if k != r]
        for c in range(4):
            cc = [k for k in range(4) if k != c]
            e1 = 1 << (4 * cr[0] + cc[0])
            e2 = 1 << (4 * cr[1] + cc[1])
            e3 = 1 << (4 * cr[2] + cc[2])
            bs = [0, e1, e2, e1 ^ e2, e3, e1 ^ e3, e2 ^ e3, e1 ^ e2 ^ e3]
            bstr = " ".join(f"0x{b:04x}#16" for b in bs)
            lines.append(
                f"theorem mob_d1_{r}_{c} (a : BitVec 16) : "
                f"xor (xor (xor (d4 (0x{bs[0]:04x}#16 ^^^ a)) (d4 (0x{bs[1]:04x}#16 ^^^ a))) "
                f"(xor (d4 (0x{bs[2]:04x}#16 ^^^ a)) (d4 (0x{bs[3]:04x}#16 ^^^ a)))) "
                f"(xor (xor (d4 (0x{bs[4]:04x}#16 ^^^ a)) (d4 (0x{bs[5]:04x}#16 ^^^ a))) "
                f"(xor (d4 (0x{bs[6]:04x}#16 ^^^ a)) (d4 (0x{bs[7]:04x}#16 ^^^ a)))) = bit a {r} {c} := by "
                f"unfold d4 d3 d2 bit; bv_decide"
            )
    # 36 deg2 identities
    for r0, r1 in combinations(range(4), 2):
        cr = [k for k in range(4) if k not in (r0, r1)]
        for c0, c1 in combinations(range(4), 2):
            cc = [k for k in range(4) if k not in (c0, c1)]
            e1 = 1 << (4 * cr[0] + cc[0])
            e2 = 1 << (4 * cr[1] + cc[1])
            bs = [0, e1, e2, e1 ^ e2]
            lines.append(
                f"theorem mob_d2_{r0}{r1}_{c0}{c1} (a : BitVec 16) : "
                f"xor (xor (d4 (0x{bs[0]:04x}#16 ^^^ a)) (d4 (0x{bs[1]:04x}#16 ^^^ a))) "
                f"(xor (d4 (0x{bs[2]:04x}#16 ^^^ a)) (d4 (0x{bs[3]:04x}#16 ^^^ a))) = "
                f"d2 (bit a {r0} {c0}) (bit a {r0} {c1}) (bit a {r1} {c0}) (bit a {r1} {c1}) := by "
                f"unfold d4 d3 d2 bit; bv_decide"
            )
    # 16 deg3 identities
    for r0, r1, r2 in combinations(range(4), 3):
        cr = [k for k in range(4) if k not in (r0, r1, r2)][0]
        for c0, c1, c2 in combinations(range(4), 3):
            cc = [k for k in range(4) if k not in (c0, c1, c2)][0]
            e1 = 1 << (4 * cr + cc)
            lines.append(
                f"theorem mob_d3_{r0}{r1}{r2}_{c0}{c1}{c2} (a : BitVec 16) : "
                f"xor (d4 (0x0000#16 ^^^ a)) (d4 (0x{e1:04x}#16 ^^^ a)) = "
                f"d3 a {r0} {r1} {r2} {c0} {c1} {c2} := by "
                f"unfold d4 d3 d2 bit; bv_decide"
            )
    lines.append("")
    lines.append("theorem bv16_eq_of_bits (x y : BitVec 16)")
    for r in range(4):
        for c in range(4):
            lines.append(f"    (h{r}{c} : bit x {r} {c} = bit y {r} {c})")
    lines.append("    : x = y := by unfold bit at *; bv_decide")
    lines.append("")
    lines.append("theorem t6_implies_valid {a2 a3 a4 a5 : BitVec 16} (h : is_t6_witness Z4 I4 a2 a3 a4 a5) :")
    lines.append("    valid_m4_t6 a2 a3 a4 = true := by")
    # Derive a5 = I4 ^^^ a2 ^^^ a3 ^^^ a4 from the 16 deg1 Mobius sums!
    for r in range(4):
        cr = [k for k in range(4) if k != r]
        for c in range(4):
            cc = [k for k in range(4) if k != c]
            e1 = 1 << (4 * cr[0] + cc[0])
            e2 = 1 << (4 * cr[1] + cc[1])
            e3 = 1 << (4 * cr[2] + cc[2])
            bs = [0, e1, e2, e1 ^ e2, e3, e1 ^ e3, e2 ^ e3, e1 ^ e2 ^ e3]
            bstr = " ".join(f"0x{b:04x}#16" for b in bs)
            lines.append(f"  have hb_{r}_{c} : bit a5 {r} {c} = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) {r} {c} := by")
            lines.append(f"    have hs := mobius8_sum h {bstr}")
            lines.append(f"    simp only [mob_d1_{r}_{c}] at hs")
            lines.append(f"    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide")
    bargs = " ".join(f"hb_{r}_{c}" for r in range(4) for c in range(4))
    lines.append(f"  have ha5 : a5 = I4 ^^^ a2 ^^^ a3 ^^^ a4 := bv16_eq_of_bits a5 (I4 ^^^ a2 ^^^ a3 ^^^ a4) {bargs}")
    lines.append("  subst ha5")
    # Derive d4 sum == true
    lines.append("  have hd4 : (xor (d4 I4) (xor (d4 a2) (xor (d4 a3) (xor (d4 a4) (d4 (I4 ^^^ a2 ^^^ a3 ^^^ a4))))) == true) = true := by")
    lines.append("    have h0 := h Z4; unfold sum6 at h0")
    lines.append("    have xz : forall x : BitVec 16, Z4 ^^^ x = x := by intro x; unfold Z4; bv_decide")
    lines.append("    rw [xz Z4, xz I4, xz a2, xz a3, xz a4, xz (I4 ^^^ a2 ^^^ a3 ^^^ a4), det4_zero] at h0")
    lines.append("    simpa using h0")
    # Derive all 36 m2_eq == true
    for r0, r1 in combinations(range(4), 2):
        cr = [k for k in range(4) if k not in (r0, r1)]
        for c0, c1 in combinations(range(4), 2):
            cc = [k for k in range(4) if k not in (c0, c1)]
            e1 = 1 << (4 * cr[0] + cc[0])
            e2 = 1 << (4 * cr[1] + cc[1])
            bs = [0, e1, e2, e1 ^ e2]
            bstr = " ".join(f"0x{b:04x}#16" for b in bs)
            lines.append(f"  have hm2_{r0}{r1}_{c0}{c1} : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) {r0} {r1} {c0} {c1} = true := by")
            lines.append(f"    have hs := mobius4_sum h {bstr}")
            lines.append(f"    simp only [mob_d2_{r0}{r1}_{c0}{c1}] at hs")
            lines.append(f"    have hz0 : d2 (bit Z4 {r0} {c0}) (bit Z4 {r0} {c1}) (bit Z4 {r1} {c0}) (bit Z4 {r1} {c1}) = false := by decide")
            lines.append(f"    rw [hz0] at hs; unfold m2_eq; simpa using hs")
    # Derive all 16 m3_eq == true
    for r0, r1, r2 in combinations(range(4), 3):
        cr = [k for k in range(4) if k not in (r0, r1, r2)][0]
        for c0, c1, c2 in combinations(range(4), 3):
            cc = [k for k in range(4) if k not in (c0, c1, c2)][0]
            e1 = 1 << (4 * cr + cc)
            lines.append(f"  have hm3_{r0}{r1}{r2}_{c0}{c1}{c2} : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) {r0} {r1} {r2} {c0} {c1} {c2} = true := by")
            lines.append(f"    have hs := mobius2_sum h 0x0000#16 0x{e1:04x}#16")
            lines.append(f"    simp only [mob_d3_{r0}{r1}{r2}_{c0}{c1}{c2}] at hs")
            lines.append(f"    have hz0 : d3 Z4 {r0} {r1} {r2} {c0} {c1} {c2} = false := by decide")
            lines.append(f"    rw [hz0] at hs; unfold m3_eq; simpa using hs")
    lines.append("  unfold valid_m4_t6")
    simp_list = ["hd4"] + [
        f"hm2_{r0}{r1}_{c0}{c1}" for r0, r1 in combinations(range(4), 2) for c0, c1 in combinations(range(4), 2)
    ] + [
        f"hm3_{r0}{r1}{r2}_{c0}{c1}{c2}" for r0, r1, r2 in combinations(range(4), 3) for c0, c1, c2 in combinations(range(4), 3)
    ]
    lines.append("  simp only [" + ", ".join(simp_list) + ", Bool.and_self]")
    lines.append("")

    # 4. Sequential 59-mux Krylov normalizer & complete cover over ALL 65,536 M_4(F_2) matrices!
    lines.append("-- 4. Deterministic Krylov basis normalizer covering ALL 65,536 matrices in M_4(F_2)")
    lines.append("def cols4 (c0 c1 c2 c3 : BitVec 4) : BitVec 16 :=")
    cargs = [f"(c{c}.getLsbD {r})" for r in range(4) for c in range(4)]
    lines.append("  pack16 " + " ".join(cargs))
    lines.append("")
    lines.append("def krylovTier1 (m : BitVec 16) : BitVec 16 :=")
    t1_expr = "0#16"
    for v in range(15, 0, -1):
        t1_expr = f"(let v1 := mv4 m {v}#4; let v2 := mv4 m v1; let v3 := mv4 m v2; let p := cols4 {v}#4 v1 v2 v3; if d4 p then p else {t1_expr})"
    lines.append("  " + t1_expr)
    lines.append("")
    lines.append("def krylovTier2 (m : BitVec 16) : BitVec 16 :=")
    v3_expr = "0#4"
    for v in range(15, 0, -1):
        v3_expr = f"(let v1 := mv4 m {v}#4; let v2 := mv4 m v1; if v1 != 0#4 && v1 != {v}#4 && v2 != 0#4 && v2 != {v}#4 && v2 != v1 && v2 != ({v}#4 ^^^ v1) then {v}#4 else {v3_expr})"
    lines.append(f"  let vh := {v3_expr}")
    lines.append("  if vh == 0#4 then 0#16 else")
    lines.append("    let v1 := mv4 m vh; let v2 := mv4 m v1")
    lines.append("    let p1 := cols4 vh v1 v2 1#4; let p2 := cols4 vh v1 v2 2#4")
    lines.append("    let p4 := cols4 vh v1 v2 4#4; let p8 := cols4 vh v1 v2 8#4")
    lines.append("    if d4 p1 then p1 else if d4 p2 then p2 else if d4 p4 then p4 else p8")
    lines.append("")
    lines.append("def krylovTier3 (m : BitVec 16) : BitVec 16 :=")
    v2_expr = "0#4"
    for v in range(15, 0, -1):
        v2_expr = f"(let v1 := mv4 m {v}#4; if v1 != 0#4 && v1 != {v}#4 then {v}#4 else {v2_expr})"
    lines.append(f"  let vh := {v2_expr}")
    lines.append("  if vh == 0#4 then I4 else")
    lines.append("    let v1 := mv4 m vh")
    lines.append("    let q1 := cols4 vh v1 1#4 (mv4 m 1#4); let q2 := cols4 vh v1 2#4 (mv4 m 2#4)")
    lines.append("    let q4 := cols4 vh v1 4#4 (mv4 m 4#4); let q8 := cols4 vh v1 8#4 (mv4 m 8#4)")
    lines.append("    let r1 := cols4 vh v1 1#4 2#4; let r2 := cols4 vh v1 1#4 4#4; let r3 := cols4 vh v1 1#4 8#4")
    lines.append("    let r4 := cols4 vh v1 2#4 4#4; let r5 := cols4 vh v1 2#4 8#4; let r6 := cols4 vh v1 4#4 8#4")
    lines.append("    if d4 q1 then q1 else if d4 q2 then q2 else if d4 q4 then q4 else if d4 q8 then q8")
    lines.append("    else if d4 r1 then r1 else if d4 r2 then r2 else if d4 r3 then r3")
    lines.append("    else if d4 r4 then r4 else if d4 r5 then r5 else r6")
    lines.append("")
    lines.append("def krylovP (m : BitVec 16) : BitVec 16 :=")
    lines.append("  let p1 := krylovTier1 m")
    lines.append("  if p1 != 0#16 then p1 else")
    lines.append("    let p2 := krylovTier2 m")
    lines.append("    if p2 != 0#16 then p2 else krylovTier3 m")
    lines.append("")
    lines.append(f"def isCanon (c : BitVec 16) : Bool :=")
    c_checks = [f"(c == 0x{x:04x}#16)" for x in canon_forms]
    lines.append("  " + " ||\n  ".join(" || ".join(c_checks[i : i + 6]) for i in range(0, len(c_checks), 6)))
    lines.append("")
    lines.append("theorem krylov_det_ok (m : BitVec 16) : d4 (krylovP m) = true := by")
    lines.append("  unfold krylovP krylovTier1 krylovTier2 krylovTier3 I4 cols4 mv4 pack16 d4 d3 d2 bit; bv_decide")
    lines.append("theorem krylov_in_canon_step (m p mp ip c : BitVec 16)")
    lines.append("    (h1 : p = krylovP m) (h2 : mp = mm4 m p) (h3 : ip = inv4 p) (h4 : c = mm4 ip mp) :")
    lines.append("    isCanon c = true := by")
    lines.append("  unfold krylovP krylovTier1 krylovTier2 krylovTier3 I4 cols4 mv4 pack16 d4 d3 d2 bit at h1")
    lines.append("  unfold mm4 mmEntry pack16 bit at h2 h4")
    lines.append("  unfold inv4 d3 d2 pack16 bit at h3")
    lines.append("  unfold isCanon")
    lines.append("  bv_decide")
    lines.append("theorem krylov_in_canon (m : BitVec 16) : isCanon (conj4 (krylovP m) m) = true := by")
    lines.append("  unfold conj4")
    lines.append("  exact krylov_in_canon_step m (krylovP m) (mm4 m (krylovP m)) (inv4 (krylovP m)) (mm4 (inv4 (krylovP m)) (mm4 m (krylovP m))) rfl rfl rfl rfl")
    lines.append("")

    # 5. All 78 LRAT kernel-verified bv_decide refutations!
    lines.append(f"-- 5. All {len(canon_forms)} LRAT kernel-verified bv_decide refutations (32 free bits each)")
    for x in canon_forms:
        lines.append(f"theorem unsat_c_{x:04x} (a3 a4 : BitVec 16) : valid_m4_t6 0x{x:04x}#16 a3 a4 = false := by")
        lines.append("  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide")
    lines.append("")
    lines.append("theorem unsat_of_isCanon {c a3 a4 : BitVec 16} (hc : isCanon c = true) : valid_m4_t6 c a3 a4 = false := by")
    lines.append("  unfold isCanon at hc")
    lines.append("  simp only [Bool.or_eq_true, beq_iff_eq, or_assoc] at hc")
    lines.append("  rcases hc with " + " | ".join(f"rfl" for _ in canon_forms))
    for x in canon_forms:
        lines.append(f"  . exact unsat_c_{x:04x} a3 a4")
    lines.append("")

    # 6. Master Theorems!
    lines.append("-- 6. MASTER THEOREMS: Exact Formal Lower Bounds t_even*(4; F_2) >= 8 and t_odd*(4; F_2) >= 7")
    lines.append("theorem no_m4_t6_witness (a0 a1 a2 a3 a4 a5 : BitVec 16) : Not (is_t6_witness a0 a1 a2 a3 a4 a5) := by")
    lines.append("  intro hw")
    lines.append("  cases t6_normalize hw with | intro c2 h2 =>")
    lines.append("  cases h2 with | intro c3 h3 =>")
    lines.append("  cases h3 with | intro c4 h4 =>")
    lines.append("  cases h4 with | intro c5 hn =>")
    lines.append("  have hp : d4 (krylovP c2) = true := krylov_det_ok c2")
    lines.append("  have hcj := t6_conj hp hn")
    lines.append("  have hv := t6_implies_valid hcj")
    lines.append("  have hcan : isCanon (conj4 (krylovP c2) c2) = true := krylov_in_canon c2")
    lines.append("  have hfalse := unsat_of_isCanon (a3 := conj4 (krylovP c2) c3) (a4 := conj4 (krylovP c2) c4) hcan")
    lines.append("  rw [hv] at hfalse; contradiction")
    lines.append("")
    lines.append("theorem no_m4_t5_odd_witness (a1 a2 a3 a4 a5 : BitVec 16) : Not (is_t5_odd_witness a1 a2 a3 a4 a5) := by")
    lines.append("  intro ho")
    lines.append("  apply no_m4_t6_witness Z4 a1 a2 a3 a4 a5")
    lines.append("  intro b")
    lines.append("  have hb := ho b")
    lines.append("  unfold sum6")
    lines.append("  have bz : b ^^^ Z4 = b := by unfold Z4; bv_decide")
    lines.append("  rw [bz, hb]; cases d4 b <;> rfl")
    lines.append("")
    lines.append("#print axioms no_m4_t6_witness")
    lines.append("#print axioms no_m4_t5_odd_witness")
    lines.append("end CatOSFormalM4LowerBound")
    return "\n".join(lines) + "\n"


def main() -> int:
    t0 = time.perf_counter()
    canon_forms = _compute_seq_krylov_forms()
    _req(len(canon_forms) == 78, f"Expected 78 Krylov canonical forms, got {len(canon_forms)}")
    lean_src = build_lean_formal_lower_bound_source(canon_forms)
    lean_path = THIS_DIR / "m4_t6_formal_lower_bound_v425.lean"
    lean_path.write_text(lean_src, encoding="ascii")

    lean_bin = _find_lean_via_formalgen()
    t_l = time.perf_counter()
    proc = subprocess.run([lean_bin, str(lean_path)], capture_output=True, text=True, check=False, timeout=300)
    lean_sec = round(time.perf_counter() - t_l, 3)
    if proc.returncode != 0:
        raise RuntimeError(f"Lean 4.37.1 verification failed (rc={proc.returncode}, {lean_sec}s):\nSTDOUT:\n{proc.stdout[:1200]}\nSTDERR:\n{proc.stderr[:1200]}")

    ax_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    _req(all("sorryAx" not in ln for ln in ax_lines), f"sorryAx detected in axioms: {ax_lines}")

    out: Dict[str, Any] = {
        "research_gate": "diagnostic CatOS v4.25 end-to-end Lean 4.37.1 formal proof of t_even*(4; F_2) >= 8 and t_odd*(4; F_2) >= 7",
        "lean_binary": str(lean_bin),
        "lean_file": lean_path.name,
        "lean_sha256": hashlib.sha256(lean_src.encode("ascii")).hexdigest(),
        "n_krylov_canonical_forms": len(canon_forms),
        "lean_verify_sec": lean_sec,
        "axioms_printed": ax_lines,
        "sorry_free": True,
        "theorems_proved_in_lean4": [
            "CatOSFormalM4LowerBound.no_m4_t6_witness (proves t_even*(4; F_2) >= 8)",
            "CatOSFormalM4LowerBound.no_m4_t5_odd_witness (proves t_odd*(4; F_2) >= 7)",
        ],
        "combined_exact_formal_result_with_v424": {
            "t_odd_star_m4_F2": 7,
            "t_even_star_m4_F2": 8,
            "both_bounds_machine_checked_in_lean4": True,
        },
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        "passed": True,
    }
    out_p = THIS_DIR / "m4_t6_formal_lower_bound_v425_results.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(json.dumps(out, indent=2))
    print("CATOS_V425_PART2_FORMAL_M4_LOWER_BOUND_DONE=YES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
