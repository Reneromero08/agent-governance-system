#!/usr/bin/env python3
"""
probe25_2tape_block_depth_dual_regime_axis13.py

Stage N40 Exploration Probe 25: Physical 2-Tape Deterministic Turing Machine
Block-Depth Theorem (d_eff(b) <= O(min((r_block + 1) * (log b)^2, w_span * log b))),
Honest Dual-Regime Space Bounds (Regime A Unrestricted L = 1 vs Regime B E-Epoch
IntraEpochAdaptive Conservative & Additive), Live Real 2-Tape TM Compilers +
Zero-Memo S_5 Group-Catalytic Block Evaluator + Live Rule-110 (P-Complete) Witness,
Axis 13 Carving, and Candidate 3 Formal Triple-Point Kill Record.

FRAME: exploration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - General executable 2-tape deterministic Turing machine simulator (TwoTapeTM)
    with explicit state space Q, alphabet Sigma, transition map delta(q, s1, s2)
    -> (q_next, w1, w2, d1, d2) supporting arbitrary data-dependent head pauses
    (d_i in {-1, 0, +1}) and cell overwrites while paused, instrumented with exact
    per-tape and total head-reversal counts (r_block = r_1 + r_2) and exact active
    touched-cell spans (w_span = w_span_1 + w_span_2).
  - Compiler 1 (1DFA(2) Monotonic-Sweep Boolean Matrix Squaring, depth bound
    d_1(b) <= O((r_block + 1) * (log b)^2)): exact 5-tuple configuration state
    space (q, p_1, p_2, sym_1, sym_2) plus 1 reversal-absorbing sentinel
    REV_ABSORB (using exact monotonic invariant dir_i = sign(p_i - p_i^(0)) so no
    extra direction bits are required), genuine generic N x N Boolean matrix
    squaring (P_{k+1} = P_k @ P_k, V_{k+1} = V_k | (P_k @ V_k) over ceil(log2 b)
    rounds, cross-validated against triple-loop Boolean matmul), O(log b)-round
    binary-lift reversal boundary finder, and exact monotonic-leave output tape
    reconstruction across arbitrary data-dependent pauses, overwrites, and
    reversal times (r_block = 0, 1, 2).
  - Live zero-memoization S_5 group-catalytic evaluator operating on ONE shared
    7-bit dirty permutation register tau in S_5 (|S_5| = 120 < 2^7, precomputed
    static 120 x 120 S_5 group multiplication and A_5 5-cycle commutator tables;
    ZERO runtime DAG-vertex memoization!), executing the real symbolic 1DFA(2)
    Boolean matrix-squaring circuit M -> M^2 -> M^4 of a pausing-and-overwriting
    b = 4 2-tape TM block via deterministic Disjoint-OR (sigma^{DISJ_OR_k g_k}
    = prod_k sigma^{g_k}) and Barrington 5-cycle commutators with clean stack
    instrumentation and full tau_final == tau_0 uncomputation.
  - Compiler 2 (Savitch Narrow-Active-Span Boolean Matrix Squaring, depth bound
    d_2(b) <= O(w_span * log b)): exact active-zone configuration graph
    (q, p_1, p_2, active_tape1, active_tape2) of size N = |Q| * w_1 * w_2 *
    |Sigma|^{w_span} <= |Q| * w_span^2 * |Sigma|^{w_span} = 2^{O(w_span)} with
    ceil(log2 b) Boolean matrix squaring rounds for high-reversal (r_block =
    Theta(b)) narrow-span (w_span in {3, 4}, b in {32, 64}) 2-tape TMs.
  - Live Converse Witness: fixed constant-size 12-state, 3-symbol ({0, 1, #})
    real executable 2-tape TM simulating t_ca = w_ca generations of a w_ca-wide
    Rule-110 (P-complete) cellular automaton in exact w_ca * (w_ca + 2) = O(b)
    steps (sweeping Tape 1 -> Tape 2 forward and Tape 2 -> Tape 1 backward),
    achieving exact r_block = 2 * (w_ca - 1) = Theta(sqrt(b)) and exact
    w_span = 2 * (w_ca + 2) = Theta(sqrt(b)).
  - Dual-Regime A / B non-catalytic DSPACE (clean + 7 bits, S_seed = 0) scaling
    optimizer across T = 2^40, 2^48, 2^56, 2^64 against Williams' benchmark
    sqrt(T * log2 T) (6,631,776.9 bits at T = 2^40):
      * Regime A (Unrestricted Real Arbitrary-delta 2-Tape TM, L = 1, ZERO epoch
        promise): superblock S_5 chaining S_real(T, B) = ceil(T / B) * (2 *
        d_eff(B) + 2 * log2 T) + 7 (and tight Savitch-direct comparison).
      * Regime B (Wall-2 E-Epoch IntraEpochAdaptive TM with real 2-tape b-step
        sub-block F_v): BOTH Conservative N37-parity accounting (q * w_v,
        gamma < 1/2) AND Exact Additive S_5 leaf-stack accounting (q + d,
        DSPACE(O~(T^{2/5})) for gamma <= 1/2 and DSPACE(O~(T^{1/(3-gamma)})) for
        gamma < 1, wall ONLY at gamma = 1).
VERIFICATION INPUTS:
  - Exp 25A:
      * Generic Boolean matmul bitset implementation cross-validated bit-for-bit
        against explicit O(N^3) triple-loop reference on dense and sparse matrices.
      * Compiler 1 (1DFA(2)) verified 100% bit-exact (q_final, p1_final, p2_final,
        tape1_final, tape2_final) against direct TwoTapeTM execution on:
        - TM_S5_BLOCK (b = 4, r_block = 0, pause+overwrite): exhaustive 256/256
          input tape pairs (x, y) in {0, 1}^4 x {0, 1}^4.
        - TM_MONO_PAUSE (b = 8 and b = 12, r_block = 0, pause+overwrite): 128 + 64
          stress inputs (100% exact, genuine desynchronized head pauses & overwrites).
        - TM_REV_PAUSE (b = 8 and b = 10, data-dependent r_block in {0, 1, 2}):
          128 + 64 stress inputs with explicit verified witnesses for ALL THREE
          r_block = 0, r_block = 1, and r_block = 2 (100% exact, sweeps <= r_block + 1).
      * Live Zero-Memo S_5 Group-Catalytic Evaluation of the compiled 1DFA(2)
        M -> M^2 -> M^4 circuit of TM_S5_BLOCK (b = 4):
        - Exhaustive 256/256 (x, y) pairs: 100% exact agreement with direct TM
          execution, genuine mid-run tau != tau_0 mutations, 100% tau_final == tau_0.
        - Exhaustive 120/120 dirty initial states tau_0 in S_5 on both f = 1
          (pause+overwrite active) and f = 0 witnesses: 120/120 exact & restored.
      * Compiler 2 (Savitch Narrow-Span) verified 100% bit-exact against direct
        TwoTapeTM execution across ALL initial active states:
        - w_span = 3 (w1=2, w2=1, N=64) at b = 32 and b = 64 (32/32 exhaustive each)
        - w_span = 4 (w1=2, w2=2, N=256) at b = 32 and b = 64 (64/64 exhaustive each)
        with r_block = Theta(b) reversals and verified untouched outer tape cells.
      * Live Rule-110 2-Tape TM Converse Witness verified 100% bit-exact at EVERY
        generation g = 1..w_ca against direct Rule-110 reference simulator for
        w_ca in {4, 8, 16, 32} (4 distinct non-trivial initial patterns per width),
        confirming steps = w_ca * (w_ca + 2), r_block = 2 * (w_ca - 1), and
        w_span = 2 * (w_ca + 2).
  - Exp 25B (3/3 Mandatory Negative Controls):
      * NC1: Naive O(log b) fixed-position synchronized parallel prefix (p1(t)=p2(t)=t)
        breaks massively on data-dependent pausing TM_MONO_PAUSE (b = 8, 12), while
        exact 1DFA(2) Compiler 1 achieves 100% accuracy.
      * NC2: Both NC2a (dropping sym_1, sym_2 from 1DFA(2) config state on pausing-
        and-overwriting TM_MONO_PAUSE) and NC2b (dropping 1 active cell from w_span
        in Savitch Compiler 2 on TM_NARROW_HIGH_REV) corrupt exact simulated 2-tape
        TM final state and tape output.
      * NC3: Both NC3a (explicit L = 1 unrestricted counterexample: r_block = 1 every
        b_0 = floor(T^{2/5}) steps with net advance -> R_total = T^{3/5} >> T^{1/2},
        proving scale-invariant S_real = Omega(T^{3/5} * (log T)^2) >> W for EVERY
        superblock size B in [1, T] across T = 2^40..2^64) and NC3b (Rule-110
        invariance guard proving (T / B) * sqrt(B) = T / sqrt(B) >= sqrt(T) AND
        single-fixed-TM w = t = sqrt(T) Rule-110 exceeds W for EVERY B in [1, T]).
  - Exp 25C:
      * Regime A (Unrestricted L = 1) scaling table at T = 2^40, 2^48, 2^56, 2^64
        for R_total = T^alpha (alpha in {0, 1/4, 1/3, 1/2 WALL}) and superblock
        active-span rates (w_T = T^{1/4}, T^{1/3}, T^{3/8}, Rule-110 WALL).
      * Regime B (Wall-2 E-Epoch IntraEpochAdaptive) dual Conservative & Additive
        scaling tables at T = 2^40..2^64 plugging d_eff(b) into Probe 24's S_5
        engine, explicitly carving Axis 13 (min(r_block, w_span) & P-complete
        sequential depth d).
      * Candidate 3 Formal Triple-Point Kill Record with concrete algebraic and
        numerical witnesses for all 3 obstructions.
  - Hygiene: AST stdlib-only check, pure 7-bit ASCII check, 0 em/en dashes, and
    THOUGHT/LAB/CAT_CAS/tools/frame_lint.py returning EXIT_CODE=0.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import itertools
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple


ROOT = Path(__file__).resolve().parent
SCRIPT_PATH = Path(__file__).resolve()
FRAME_LINT = next(
    (p / "tools" / "frame_lint.py" for p in ROOT.parents if (p / "tools" / "frame_lint.py").exists()),
    ROOT.parents[8] / "tools" / "frame_lint.py",
)

# Symbolic circuit AST node type:
#   ("C", 0|1) | ("X", idx) | ("Y", idx) | ("N", child)
#   | ("A", left, right) | ("D", tuple_of_mutually_exclusive_children)
CircNode = Tuple[object, ...]


# ============================================================================
# 1. Genuine Executable 2-Tape Deterministic Turing Machine Simulator
# ============================================================================

@dataclass(frozen=True)
class TMRunResult:
    """Exact instrumented execution transcript of a 2-tape deterministic TM."""

    q_final: int
    p1_final: int
    p2_final: int
    tape1_final: Tuple[int, ...]
    tape2_final: Tuple[int, ...]
    steps: int
    reversals_tape1: int
    reversals_tape2: int
    r_block: int
    w_span_1: int
    w_span_2: int
    w_span: int
    min_p1: int
    max_p1: int
    min_p2: int
    max_p2: int
    pause_steps_t1: int
    pause_steps_t2: int
    overwrite_while_paused_steps: int


class TwoTapeTM:
    """Real executable deterministic 2-tape Turing Machine simulator.

    Transition table delta maps (q, s1, s2) -> (q_next, w1, w2, d1, d2) where:
      - q, q_next in 0..num_states - 1
      - s1, s2, w1, w2 in 0..alphabet_size - 1
      - d1, d2 in {-1, 0, +1} (move left, stay/pause, move right)
    """

    def __init__(
        self,
        name: str,
        num_states: int,
        alphabet_size: int,
        delta: Dict[Tuple[int, int, int], Tuple[int, int, int, int, int]],
    ) -> None:
        self.name = name
        self.num_states = num_states
        self.alphabet_size = alphabet_size
        self.delta = dict(delta)
        # Validate completeness and move alphabet
        for q in range(num_states):
            for s1 in range(alphabet_size):
                for s2 in range(alphabet_size):
                    key = (q, s1, s2)
                    if key not in self.delta:
                        raise ValueError(f"{name}: missing transition for {key}")
                    qn, w1, w2, d1, d2 = self.delta[key]
                    if not (0 <= qn < num_states):
                        raise ValueError(f"{name}: invalid q_next {qn}")
                    if not (0 <= w1 < alphabet_size and 0 <= w2 < alphabet_size):
                        raise ValueError(f"{name}: invalid write symbol ({w1}, {w2})")
                    if d1 not in (-1, 0, 1) or d2 not in (-1, 0, 1):
                        raise ValueError(f"{name}: invalid head move ({d1}, {d2})")

    def run(
        self,
        tape1_init: Sequence[int],
        tape2_init: Sequence[int],
        steps: int,
        q0: int = 0,
        p1_0: int = 0,
        p2_0: int = 0,
        record_trace: bool = False,
    ) -> Tuple[TMRunResult, Optional[List[Tuple[int, int, int, int, int]]]]:
        """Execute exactly `steps` steps and return instrumented metrics."""
        t1 = list(tape1_init)
        t2 = list(tape2_init)
        len1 = len(t1)
        len2 = len(t2)
        q = q0
        p1 = p1_0
        p2 = p2_0

        last_dir1 = 0
        last_dir2 = 0
        rev1 = 0
        rev2 = 0
        touched1: Set[int] = {p1}
        touched2: Set[int] = {p2}
        pause1 = 0
        pause2 = 0
        ow_pause = 0
        trace: Optional[List[Tuple[int, int, int, int, int]]] = [] if record_trace else None

        for _ in range(steps):
            if not (0 <= p1 < len1 and 0 <= p2 < len2):
                raise IndexError(
                    f"{self.name}: head out of tape bounds (p1={p1}/{len1}, p2={p2}/{len2})"
                )
            s1 = t1[p1]
            s2 = t2[p2]
            if trace is not None:
                trace.append((q, p1, p2, s1, s2))
            qn, w1, w2, d1, d2 = self.delta[(q, s1, s2)]
            t1[p1] = w1
            t2[p2] = w2

            if d1 == 0:
                pause1 += 1
                if w1 != s1:
                    ow_pause += 1
            else:
                if last_dir1 != 0 and d1 != last_dir1:
                    rev1 += 1
                last_dir1 = d1

            if d2 == 0:
                pause2 += 1
                if w2 != s2:
                    ow_pause += 1
            else:
                if last_dir2 != 0 and d2 != last_dir2:
                    rev2 += 1
                last_dir2 = d2

            p1 += d1
            p2 += d2
            q = qn
            if 0 <= p1 < len1:
                touched1.add(p1)
            if 0 <= p2 < len2:
                touched2.add(p2)

        if trace is not None and 0 <= p1 < len1 and 0 <= p2 < len2:
            trace.append((q, p1, p2, t1[p1], t2[p2]))

        res = TMRunResult(
            q_final=q,
            p1_final=p1,
            p2_final=p2,
            tape1_final=tuple(t1),
            tape2_final=tuple(t2),
            steps=steps,
            reversals_tape1=rev1,
            reversals_tape2=rev2,
            r_block=rev1 + rev2,
            w_span_1=len(touched1),
            w_span_2=len(touched2),
            w_span=len(touched1) + len(touched2),
            min_p1=min(touched1),
            max_p1=max(touched1),
            min_p2=min(touched2),
            max_p2=max(touched2),
            pause_steps_t1=pause1,
            pause_steps_t2=pause2,
            overwrite_while_paused_steps=ow_pause,
        )
        return res, trace


# ============================================================================
# 2. Generic Boolean Matrix Multiplication & Squaring (Bitset + Reference)
# ============================================================================

def bool_identity(n: int) -> List[int]:
    """Return N x N Boolean identity matrix as list of N-bit row bitmasks."""
    return [1 << i for i in range(n)]


def bool_matmul_bitsets(a_rows: Sequence[int], b_rows: Sequence[int]) -> List[int]:
    """Genuine generic Boolean matrix product (A @ B)[i, j] = OR_k (A[i, k] & B[k, j]).

    Each row i is stored as an integer bitmask where bit j is entry (i, j).
    Works identically for arbitrary deterministic or non-deterministic Boolean matrices.
    """
    out: List[int] = [0] * len(a_rows)
    for i, row_mask in enumerate(a_rows):
        acc = 0
        m = row_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            acc |= b_rows[k]
            m ^= lsb
        out[i] = acc
    return out


def bool_or_matrices(a_rows: Sequence[int], b_rows: Sequence[int]) -> List[int]:
    """Entrywise Boolean OR of two N x N bitset matrices."""
    return [a | b for a, b in zip(a_rows, b_rows)]


def bool_matmul_naive_reference(a_rows: Sequence[int], b_rows: Sequence[int], n: int) -> List[int]:
    """Explicit O(N^3) triple-loop Boolean matrix product for cross-validation."""
    out: List[int] = [0] * n
    for i in range(n):
        row_acc = 0
        for j in range(n):
            val = 0
            for k in range(n):
                if ((a_rows[i] >> k) & 1) and ((b_rows[k] >> j) & 1):
                    val = 1
                    break
            if val:
                row_acc |= (1 << j)
        out[i] = row_acc
    return out


def verify_bool_matmul_equivalence() -> Dict[str, object]:
    """Cross-validate bitset Boolean matmul against O(N^3) triple-loop reference."""
    rng = random.Random(25001)
    n = 24
    # Test both dense random and sparse deterministic Boolean matrices
    a_dense = [rng.getrandbits(n) for _ in range(n)]
    b_dense = [rng.getrandbits(n) for _ in range(n)]
    fast_dense = bool_matmul_bitsets(a_dense, b_dense)
    ref_dense = bool_matmul_naive_reference(a_dense, b_dense, n)
    assert fast_dense == ref_dense

    a_det = [1 << rng.randrange(n) for _ in range(n)]
    b_det = [1 << rng.randrange(n) for _ in range(n)]
    fast_det = bool_matmul_bitsets(a_det, b_det)
    ref_det = bool_matmul_naive_reference(a_det, b_det, n)
    assert fast_det == ref_det

    return {
        "matrix_dim_N": n,
        "dense_random_bit_exact": True,
        "sparse_deterministic_bit_exact": True,
    }


def bool_matrix_power_squaring(mat: Sequence[int], steps: int) -> Tuple[List[int], int]:
    """Compute mat^steps via repeated Boolean matrix squaring (ceil(log2 steps) rounds)."""
    n = len(mat)
    if steps == 0:
        return bool_identity(n), 0
    res = bool_identity(n)
    base = list(mat)
    k = steps
    squaring_rounds = 0
    while k > 0:
        if k & 1:
            res = bool_matmul_bitsets(res, base)
        k >>= 1
        if k > 0:
            base = bool_matmul_bitsets(base, base)
            squaring_rounds += 1
    return res, squaring_rounds


# ============================================================================
# 3. Compiler 1: Exact 1DFA(2) Monotonic-Sweep Boolean Matrix Squaring
#    d_1(b) <= O((r_block + 1) * (log b)^2)
# ============================================================================

@dataclass(frozen=True)
class OneDFA2CompileResult:
    """Output of Compiler 1 (1DFA(2) monotonic-sweep Boolean matrix squaring)."""

    q_final: int
    p1_final: int
    p2_final: int
    tape1_final: Tuple[int, ...]
    tape2_final: Tuple[int, ...]
    sweeps_executed: int
    total_squaring_rounds: int
    max_config_graph_states: int
    exact_circuit_depth_ub: int
    sweep_step_counts: Tuple[int, ...]


def _sign(x: int) -> int:
    if x > 0:
        return 1
    if x < 0:
        return -1
    return 0


def compile_and_eval_1dfa2_block(
    tm: TwoTapeTM,
    tape1_init: Sequence[int],
    tape2_init: Sequence[int],
    steps: int,
    q0: int = 0,
    p1_0: int = 0,
    p2_0: int = 0,
    drop_sym_state_bug: bool = False,
) -> OneDFA2CompileResult:
    """Compile and execute a b-step 2-tape TM block via 1DFA(2) Boolean matrix squaring.

    Configuration space per monotonic sweep starting at (p1_start, p2_start):
      C = {(q, p1, p2, sym1, sym2) : q in Q, p1 in [lo1, hi1], p2 in [lo2, hi2],
           sym1, sym2 in Sigma} union {REV_ABSORB}

    Exact monotonic invariant:
      During a reversal-free sweep starting at (p1_start, p2_start), once head i
      leaves p_i_start in direction +1 (or -1), it can never return to p_i_start
      without reversing. Therefore dir_i = sign(p_i - p_i_start) is uniquely
      determined by p_i alone!
      - If head i moves (d_i != 0, no reversal): p_i' = p_i + d_i is a FRESH cell
        never visited in this sweep, so sym_i' = T_i^{(sweep_start)}[p_i'].
      - If head i pauses (d_i == 0): p_i' = p_i, and sym_i' = w_i (the newly
        written symbol!).
      - If either head attempts a reversal (dir_i != 0 and d_i == -dir_i): the
        transition goes to REV_ABSORB (self-looping sentinel).

    When drop_sym_state_bug=True (used strictly for NC2a negative control), the
    configuration collapses to (q, p1, p2) by always re-reading the stale initial
    tape symbol T_i^{(sweep_start)}[p_i] even when a head pauses and overwrites.
    """
    t1 = list(tape1_init)
    t2 = list(tape2_init)
    len1 = len(t1)
    len2 = len(t2)
    q_cur = q0
    p1_cur = p1_0
    p2_cur = p2_0
    t_rem = steps

    sweeps_executed = 0
    total_squaring_rounds = 0
    max_states = 0
    exact_depth_ub = 0
    sweep_step_counts: List[int] = []

    Q = tm.num_states
    S = tm.alphabet_size

    while t_rem > 0:
        sweeps_executed += 1
        lo1 = max(0, p1_cur - t_rem)
        hi1 = min(len1 - 1, p1_cur + t_rem)
        lo2 = max(0, p2_cur - t_rem)
        hi2 = min(len2 - 1, p2_cur + t_rem)
        w1_box = hi1 - lo1 + 1
        w2_box = hi2 - lo2 + 1

        if drop_sym_state_bug:
            # Crippled state space (q, p1, p2) without (sym1, sym2) for NC2a
            def enc_bug(q: int, p1: int, p2: int) -> int:
                return ((q * w1_box + (p1 - lo1)) * w2_box + (p2 - lo2))

            n_reg = Q * w1_box * w2_box
            rev_id = n_reg
            n_tot = n_reg + 1
            mat: List[int] = [0] * n_tot
            mat[rev_id] = 1 << rev_id
            leave_meta: List[Optional[Tuple[int, int, int, int, int, int]]] = [None] * n_tot

            for q in range(Q):
                for p1 in range(lo1, hi1 + 1):
                    dir1 = _sign(p1 - p1_cur)
                    s1 = t1[p1]
                    for p2 in range(lo2, hi2 + 1):
                        dir2 = _sign(p2 - p2_cur)
                        s2 = t2[p2]
                        u = enc_bug(q, p1, p2)
                        qn, w1, w2, d1, d2 = tm.delta[(q, s1, s2)]
                        if (dir1 != 0 and d1 == -dir1) or (dir2 != 0 and d2 == -dir2):
                            mat[u] = 1 << rev_id
                            continue
                        p1n = p1 + d1
                        p2n = p2 + d2
                        if not (lo1 <= p1n <= hi1 and lo2 <= p2n <= hi2):
                            mat[u] = 1 << rev_id
                            continue
                        v = enc_bug(qn, p1n, p2n)
                        mat[u] = 1 << v
                        leave_meta[u] = (p1, p2, w1, w2, d1, d2)

            c0 = enc_bug(q_cur, p1_cur, p2_cur)

            def dec_bug(idx: int) -> Tuple[int, int, int, int, int]:
                rem, o2 = divmod(idx, w2_box)
                q_d, o1 = divmod(rem, w1_box)
                p1_d = lo1 + o1
                p2_d = lo2 + o2
                return q_d, p1_d, p2_d, t1[p1_d], t2[p2_d]

            dec_fn = dec_bug
        else:
            # Exact 1DFA(2) 5-tuple state space (q, p1, p2, sym1, sym2)
            def enc_exact(q: int, p1: int, p2: int, s1: int, s2: int) -> int:
                return ((((q * w1_box + (p1 - lo1)) * w2_box + (p2 - lo2)) * S + s1) * S + s2)

            n_reg = Q * w1_box * w2_box * S * S
            rev_id = n_reg
            n_tot = n_reg + 1
            mat = [0] * n_tot
            mat[rev_id] = 1 << rev_id
            leave_meta = [None] * n_tot

            for q in range(Q):
                for p1 in range(lo1, hi1 + 1):
                    dir1 = _sign(p1 - p1_cur)
                    for p2 in range(lo2, hi2 + 1):
                        dir2 = _sign(p2 - p2_cur)
                        for s1 in range(S):
                            for s2 in range(S):
                                u = enc_exact(q, p1, p2, s1, s2)
                                qn, w1, w2, d1, d2 = tm.delta[(q, s1, s2)]
                                if (dir1 != 0 and d1 == -dir1) or (dir2 != 0 and d2 == -dir2):
                                    mat[u] = 1 << rev_id
                                    continue
                                p1n = p1 + d1
                                p2n = p2 + d2
                                if not (lo1 <= p1n <= hi1 and lo2 <= p2n <= hi2):
                                    mat[u] = 1 << rev_id
                                    continue
                                s1n = w1 if d1 == 0 else t1[p1n]
                                s2n = w2 if d2 == 0 else t2[p2n]
                                v = enc_exact(qn, p1n, p2n, s1n, s2n)
                                mat[u] = 1 << v
                                leave_meta[u] = (p1, p2, w1, w2, d1, d2)

            c0 = enc_exact(q_cur, p1_cur, p2_cur, t1[p1_cur], t2[p2_cur])

            def dec_exact(idx: int) -> Tuple[int, int, int, int, int]:
                rem, s2_d = divmod(idx, S)
                rem, s1_d = divmod(rem, S)
                rem, o2 = divmod(rem, w2_box)
                q_d, o1 = divmod(rem, w1_box)
                return q_d, lo1 + o1, lo2 + o2, s1_d, s2_d

            dec_fn = dec_exact

        if n_tot > max_states:
            max_states = n_tot

        # Build powers (P_k, V_k) via genuine repeated Boolean matrix squaring:
        #   P_k = M^{2^k}
        #   V_k[u, v] = 1 iff state v is visited at some step 0 <= t < 2^k from u
        k_max = max(1, (t_rem).bit_length())
        P_pow: List[List[int]] = [mat]
        V_pow: List[List[int]] = [bool_identity(n_tot)]
        for _ in range(k_max - 1):
            p_prev = P_pow[-1]
            v_prev = V_pow[-1]
            p_next = bool_matmul_bitsets(p_prev, p_prev)
            v_next = bool_or_matrices(v_prev, bool_matmul_bitsets(p_prev, v_prev))
            P_pow.append(p_next)
            V_pow.append(v_next)
            total_squaring_rounds += 1

        # Exact circuit depth for this monotonic sweep:
        #   k_max squaring rounds * (1 + ceil(log2 n_tot)) depth per Boolean matmul
        exact_depth_ub += k_max * (1 + math.ceil(math.log2(max(2, n_tot))))

        # Find exact number of reversal-free steps t_used <= t_rem in O(log b) lookups:
        # Starting at u = c0, jump by 2^j whenever landing state != rev_id.
        u_pos = c0
        t_used = 0
        vis_mask = 0
        for j in range(k_max - 1, -1, -1):
            step_j = 1 << j
            if t_used + step_j <= t_rem:
                dest_mask = P_pow[j][u_pos]
                assert dest_mask.bit_count() == 1
                v_cand = dest_mask.bit_length() - 1
                if v_cand != rev_id:
                    vis_mask |= V_pow[j][u_pos]
                    u_pos = v_cand
                    t_used += step_j

        sweep_step_counts.append(t_used)

        # Monotonic-leave tape readout from visited set vis_mask and end state u_pos:
        # Because each head moves monotonically during [0, t_used), any cell j is
        # left (d_i != 0) AT MOST ONCE during [0, t_used).
        q_end, p1_end, p2_end, s1_end, s2_end = dec_fn(u_pos)
        t1_new = list(t1)
        t2_new = list(t2)

        m = vis_mask
        while m:
            lsb = m & -m
            u_vis = lsb.bit_length() - 1
            m ^= lsb
            meta = leave_meta[u_vis]
            if meta is not None:
                p1_v, p2_v, w1_v, w2_v, d1_v, d2_v = meta
                if d1_v != 0:
                    t1_new[p1_v] = w1_v
                if d2_v != 0:
                    t2_new[p2_v] = w2_v

        # Final cell currently under each head holds sym_i(u_pos)
        t1_new[p1_end] = s1_end
        t2_new[p2_end] = s2_end
        t1 = t1_new
        t2 = t2_new

        t_rem -= t_used
        q_cur, p1_cur, p2_cur = q_end, p1_end, p2_end

        if t_rem > 0:
            # Execute the single reversal transition at step t_used directly
            s1_r = t1[p1_cur]
            s2_r = t2[p2_cur]
            qn, w1, w2, d1, d2 = tm.delta[(q_cur, s1_r, s2_r)]
            t1[p1_cur] = w1
            t2[p2_cur] = w2
            p1_cur += d1
            p2_cur += d2
            q_cur = qn
            t_rem -= 1

    return OneDFA2CompileResult(
        q_final=q_cur,
        p1_final=p1_cur,
        p2_final=p2_cur,
        tape1_final=tuple(t1),
        tape2_final=tuple(t2),
        sweeps_executed=sweeps_executed,
        total_squaring_rounds=total_squaring_rounds,
        max_config_graph_states=max_states,
        exact_circuit_depth_ub=exact_depth_ub,
        sweep_step_counts=tuple(sweep_step_counts),
    )


# ============================================================================
# 4. Live Zero-Memoization S_5 Group-Catalytic Evaluator on Compiled 1DFA(2)
#    (ONE shared 7-bit dirty register tau in S_5, ZERO DAG memoization!)
# ============================================================================

class S5GroupAlgebra:
    """Exact S_5 (120 elements) & A_5 (60 elements) permutation group algebra.

    Elements are indexed 0..119 (fits in ONE 7-bit dirty catalytic register tau).
    Composition convention: (p * q)(i) = q[p[i]] (left-to-right action).
    """

    def __init__(self) -> None:
        self.perms: List[Tuple[int, int, int, int, int]] = list(itertools.permutations(range(5)))
        self.index_of: Dict[Tuple[int, int, int, int, int], int] = {
            p: i for i, p in enumerate(self.perms)
        }
        self.id_idx: int = self.index_of[(0, 1, 2, 3, 4)]
        n = len(self.perms)
        assert n == 120

        self.mul: List[List[int]] = [[0] * n for _ in range(n)]
        self.inv: List[int] = [0] * n
        for i, p in enumerate(self.perms):
            inv_p = [0] * 5
            for k, v in enumerate(p):
                inv_p[v] = k
            self.inv[i] = self.index_of[tuple(inv_p)]  # type: ignore[arg-type]
            for j, q in enumerate(self.perms):
                self.mul[i][j] = self.index_of[(q[p[0]], q[p[1]], q[p[2]], q[p[3]], q[p[4]])]

        # Classify 5-cycles (all 24 are in A_5 and form a single conjugacy class in S_5,
        # and every 5-cycle is a commutator [alpha, beta] of two 5-cycles in A_5!)
        self.five_cycles: List[int] = []
        for i in range(n):
            if self._order(i) == 5:
                self.five_cycles.append(i)
        assert len(self.five_cycles) == 24

        # Precompute exact commutator decomposition [alpha, beta] = sigma for EVERY 5-cycle
        # (static group algebra table only -- zero runtime circuit memoization!)
        self.comm_pair: Dict[int, Tuple[int, int]] = {}
        for a in self.five_cycles:
            a_inv = self.inv[a]
            for b in self.five_cycles:
                b_inv = self.inv[b]
                c = self.mul[self.mul[self.mul[a][b]][a_inv]][b_inv]
                if c in self.five_cycles and c not in self.comm_pair:
                    self.comm_pair[c] = (a, b)
            if len(self.comm_pair) == 24:
                break
        assert len(self.comm_pair) == 24

        # Canonical output 5-cycle (1, 2, 3, 4, 0)
        self.sigma_out: int = self.index_of[(1, 2, 3, 4, 0)]
        assert self.sigma_out in self.comm_pair

    def _order(self, idx: int) -> int:
        cur = self.id_idx
        for k in range(1, 10):
            cur = self.mul[cur][idx]
            if cur == self.id_idx:
                return k
        return -1


def _circ_and(a: CircNode, b: CircNode) -> CircNode:
    if a == ("C", 0) or b == ("C", 0):
        return ("C", 0)
    if a == ("C", 1):
        return b
    if b == ("C", 1):
        return a
    return ("A", a, b)


def _circ_disj_or(items: Sequence[CircNode]) -> CircNode:
    filtered = [it for it in items if it != ("C", 0)]
    if not filtered:
        return ("C", 0)
    if len(filtered) == 1:
        return filtered[0]
    return ("D", tuple(filtered))


def _circ_lit(tape: int, idx: int, val: int) -> CircNode:
    if tape == 1:
        return ("X", idx) if val == 1 else ("NX", idx)
    return ("Y", idx) if val == 1 else ("NY", idx)


def build_symbolic_1dfa2_squaring_circuit_b4(tm: TwoTapeTM) -> Dict[str, object]:
    """Compile a b = 4 monotonic 2-tape TM block symbolically via 1DFA(2) M -> M^2 -> M^4.

    Every Disjoint-OR ("D", ...) combines strictly mutually exclusive deterministic
    TM transition paths (for any input (x, y), at most ONE child evaluates to 1).
    No runtime memoization is performed; constant folding only prunes statically
    impossible TM edges independent of the input (x, y).
    """
    b = 4
    reach: List[Set[Tuple[int, int, int, int, int]]] = [
        {(0, 0, 0, s1, s2) for s1 in (0, 1) for s2 in (0, 1)}
    ]
    m1: Dict[Tuple[Tuple[int, int, int, int, int], Tuple[int, int, int, int, int]], CircNode] = {}
    for t in range(b):
        nxt: Set[Tuple[int, int, int, int, int]] = set()
        for u in sorted(reach[t]):
            q, p1, p2, s1, s2 = u
            qn, w1, w2, d1, d2 = tm.delta[(q, s1, s2)]
            assert d1 in (0, 1) and d2 in (0, 1)
            p1n = p1 + d1
            p2n = p2 + d2
            s1_cands = (w1,) if d1 == 0 else (0, 1)
            s2_cands = (w2,) if d2 == 0 else (0, 1)
            for s1n in s1_cands:
                for s2n in s2_cands:
                    v = (qn, p1n, p2n, s1n, s2n)
                    nxt.add(v)
                    e1: CircNode = ("C", 1) if d1 == 0 else _circ_lit(1, p1n, s1n)
                    e2: CircNode = ("C", 1) if d2 == 0 else _circ_lit(2, p2n, s2n)
                    m1[(u, v)] = _circ_and(e1, e2)
        reach.append(nxt)

    # Squaring round 1: M^2 = M @ M
    m1_by_u: Dict[Tuple[int, int, int, int, int], List[Tuple[Tuple[int, int, int, int, int], CircNode]]] = {}
    for (u, v), expr in m1.items():
        m1_by_u.setdefault(u, []).append((v, expr))

    m2: Dict[Tuple[Tuple[int, int, int, int, int], Tuple[int, int, int, int, int]], CircNode] = {}
    for u in sorted(reach[0] | reach[2]):
        acc: Dict[Tuple[int, int, int, int, int], List[CircNode]] = {}
        for k, e_uk in m1_by_u.get(u, []):
            for v, e_kv in m1_by_u.get(k, []):
                acc.setdefault(v, []).append(_circ_and(e_uk, e_kv))
        for v, lst in sorted(acc.items()):
            m2[(u, v)] = _circ_disj_or(lst)

    # Squaring round 2: v_4 = v_0 @ M^2 @ M^2 (= v_0 @ M^4)
    m2_by_u: Dict[Tuple[int, int, int, int, int], List[Tuple[Tuple[int, int, int, int, int], CircNode]]] = {}
    for (u, v), expr in m2.items():
        m2_by_u.setdefault(u, []).append((v, expr))

    v4: Dict[Tuple[int, int, int, int, int], List[CircNode]] = {}
    for u0 in sorted(reach[0]):
        _, _, _, s1_0, s2_0 = u0
        e0 = _circ_and(_circ_lit(1, 0, s1_0), _circ_lit(2, 0, s2_0))
        for k, e_02 in m2_by_u.get(u0, []):
            for vf, e_24 in m2_by_u.get(k, []):
                v4.setdefault(vf, []).append(_circ_and(e0, _circ_and(e_02, e_24)))

    v4_circ = {vf: _circ_disj_or(lst) for vf, lst in sorted(v4.items())}
    q_final_bit_circ = _circ_disj_or([expr for vf, expr in sorted(v4_circ.items()) if vf[0] == 1])

    def measure_and_depth(node: CircNode) -> int:
        tag = node[0]
        if tag in ("C", "X", "Y", "NX", "NY"):
            return 0
        if tag == "N":
            return measure_and_depth(node[1])  # type: ignore[arg-type]
        if tag == "A":
            return 1 + max(measure_and_depth(node[1]), measure_and_depth(node[2]))  # type: ignore[arg-type]
        return max(measure_and_depth(c) for c in node[1])  # type: ignore[union-attr]

    def measure_std_or_depth(node: CircNode) -> int:
        tag = node[0]
        if tag in ("C", "X", "Y", "NX", "NY"):
            return 0
        if tag == "N":
            return measure_std_or_depth(node[1])  # type: ignore[arg-type]
        if tag == "A":
            return 1 + max(measure_std_or_depth(node[1]), measure_std_or_depth(node[2]))  # type: ignore[arg-type]
        children = node[1]  # type: ignore[assignment]
        return math.ceil(math.log2(len(children))) + max(measure_std_or_depth(c) for c in children)

    return {
        "circuit": q_final_bit_circ,
        "reach_sizes_t0_to_t4": [len(r) for r in reach],
        "and_commutator_depth": measure_and_depth(q_final_bit_circ),
        "standard_fanin2_circuit_depth": measure_std_or_depth(q_final_bit_circ),
    }


def eval_circuit_s5_live_no_memo(
    s5: S5GroupAlgebra,
    circuit: CircNode,
    x_bits: Sequence[int],
    y_bits: Sequence[int],
    tau_init: int,
    sigma: int,
) -> Dict[str, object]:
    """LIVE ZERO-MEMOIZATION S_5 group-catalytic evaluation on ONE 7-bit register tau.

    Executes:
      1. Forward pass: tau <- tau * sigma^{circuit(x, y)}
      2. Readout bit:  out_bit = 0 if tau == tau_init else 1 (asserting exact sigma^bit)
      3. Reverse pass: tau <- tau * (sigma^{-1})^{circuit(x, y)} -> restores tau == tau_init!

    ZERO DAG-vertex memoization; instruments exact S_5 group op count, mid-run
    mutation (tau != tau_init), and exact peak clean stack bits.
    """
    mul = s5.mul
    inv = s5.inv
    comm_pair = s5.comm_pair

    tau = tau_init
    op_count = 0
    mid_mutated = False
    cur_stack_bits = 0
    peak_stack_bits = 0

    def rec(node: CircNode, sig: int) -> None:
        nonlocal tau, op_count, mid_mutated, cur_stack_bits, peak_stack_bits
        tag = node[0]
        if tag == "C":
            if node[1] == 1:
                tau = mul[tau][sig]
                op_count += 1
                if tau != tau_init:
                    mid_mutated = True
            return
        if tag == "X":
            if x_bits[node[1]]:  # type: ignore[index]
                tau = mul[tau][sig]
                op_count += 1
                if tau != tau_init:
                    mid_mutated = True
            return
        if tag == "NX":
            if not x_bits[node[1]]:  # type: ignore[index]
                tau = mul[tau][sig]
                op_count += 1
                if tau != tau_init:
                    mid_mutated = True
            return
        if tag == "Y":
            if y_bits[node[1]]:  # type: ignore[index]
                tau = mul[tau][sig]
                op_count += 1
                if tau != tau_init:
                    mid_mutated = True
            return
        if tag == "NY":
            if not y_bits[node[1]]:  # type: ignore[index]
                tau = mul[tau][sig]
                op_count += 1
                if tau != tau_init:
                    mid_mutated = True
            return
        if tag == "N":
            tau = mul[tau][sig]
            op_count += 1
            if tau != tau_init:
                mid_mutated = True
            rec(node[1], inv[sig])  # type: ignore[arg-type]
            return
        if tag == "A":
            # Barrington 5-cycle commutator [alpha, beta] = sig: 2 clean phase bits
            alpha, beta = comm_pair[sig]
            cur_stack_bits += 2
            if cur_stack_bits > peak_stack_bits:
                peak_stack_bits = cur_stack_bits
            left: CircNode = node[1]   # type: ignore[assignment]
            right: CircNode = node[2]  # type: ignore[assignment]
            rec(left, alpha)
            rec(right, beta)
            rec(left, inv[alpha])
            rec(right, inv[beta])
            cur_stack_bits -= 2
            return
        if tag == "D":
            # Mutually exclusive deterministic path OR: linear product in S_5!
            children: Tuple[CircNode, ...] = node[1]  # type: ignore[assignment]
            idx_bits = max(1, math.ceil(math.log2(len(children))))
            cur_stack_bits += idx_bits
            if cur_stack_bits > peak_stack_bits:
                peak_stack_bits = cur_stack_bits
            for child in children:
                rec(child, sig)
            cur_stack_bits -= idx_bits
            return
        raise ValueError(f"Unknown circuit tag: {tag}")

    # Forward pass
    rec(circuit, sigma)
    tau_after_forward = tau
    if tau_after_forward == tau_init:
        decoded_bit = 0
    elif tau_after_forward == mul[tau_init][sigma]:
        decoded_bit = 1
    else:
        raise AssertionError(
            f"S_5 catalytic invariant violated: tau_after_forward={tau_after_forward} "
            f"not in {{tau_init={tau_init}, tau_init*sigma={mul[tau_init][sigma]}}}"
        )
    ops_forward = op_count

    # Uncomputation pass (restores shared 7-bit register tau identically to tau_init)
    rec(circuit, inv[sigma])
    tau_final = tau
    assert tau_final == tau_init, f"tau failed to restore: {tau_final} != {tau_init}"

    return {
        "decoded_bit": decoded_bit,
        "tau_init": tau_init,
        "tau_after_forward": tau_after_forward,
        "tau_final": tau_final,
        "tau_restored_exact": (tau_final == tau_init),
        "mid_run_mutated": mid_mutated,
        "s5_ops_forward": ops_forward,
        "s5_ops_total_with_uncompute": op_count,
        "peak_clean_stack_bits": peak_stack_bits,
        "dirty_register_bits": 7,
    }


# ============================================================================
# 5. Compiler 2: Exact Savitch Narrow-Active-Span Squaring
#    d_2(b) <= O(w_span * log b)
# ============================================================================

@dataclass(frozen=True)
class SavitchCompileResult:
    """Output of Compiler 2 (Savitch active-zone configuration-graph squaring)."""

    q_final: int
    p1_final: int
    p2_final: int
    active_tape1_final: Tuple[int, ...]
    active_tape2_final: Tuple[int, ...]
    w_span: int
    graph_states_N: int
    squaring_rounds: int
    exact_circuit_depth_ub: int
    overflowed: bool


def compile_and_eval_savitch_narrow_span(
    tm: TwoTapeTM,
    tape1_init: Sequence[int],
    tape2_init: Sequence[int],
    steps: int,
    lo1: int,
    w1: int,
    lo2: int,
    w2: int,
    q0: int = 0,
    p1_0: int = 0,
    p2_0: int = 0,
) -> SavitchCompileResult:
    """Compile and execute a b-step 2-tape TM block via Savitch active-span squaring.

    Active-zone configuration space:
      C_active = Q x [w1] x [w2] x Sigma^{w1} x Sigma^{w2}
      Size N = |Q| * w1 * w2 * |Sigma|^{w1 + w2} <= |Q| * w_span^2 * |Sigma|^{w_span}
             = 2^{O(w_span)} (plus 1 overflow sentinel if a head exits the window).
    Exact repeated Boolean matrix squaring computes A^steps in ceil(log2 steps)
    squaring rounds -> circuit depth d_2(b) = ceil(log2 b) * (1 + ceil(log2 N))
    = O(w_span * log b).
    """
    Q = tm.num_states
    S = tm.alphabet_size
    assert S == 2, "Savitch bit-packed active tape expects binary alphabet Sigma = {0, 1}"
    n_t1 = 1 << w1
    n_t2 = 1 << w2
    n_reg = Q * w1 * w2 * n_t1 * n_t2
    ovf_id = n_reg
    n_tot = n_reg + 1

    def enc(q: int, o1: int, o2: int, m1: int, m2: int) -> int:
        return ((((q * w1 + o1) * w2 + o2) * n_t1 + m1) * n_t2 + m2)

    def dec(idx: int) -> Tuple[int, int, int, int, int]:
        rem, m2 = divmod(idx, n_t2)
        rem, m1 = divmod(rem, n_t1)
        rem, o2 = divmod(rem, w2)
        q_d, o1 = divmod(rem, w1)
        return q_d, o1, o2, m1, m2

    # Build exact N x N Boolean 1-step transition matrix on C_active
    mat: List[int] = [0] * n_tot
    mat[ovf_id] = 1 << ovf_id
    for q in range(Q):
        for o1 in range(w1):
            for o2 in range(w2):
                for m1 in range(n_t1):
                    s1 = (m1 >> o1) & 1
                    for m2 in range(n_t2):
                        s2 = (m2 >> o2) & 1
                        u = enc(q, o1, o2, m1, m2)
                        qn, w1_sym, w2_sym, d1, d2 = tm.delta[(q, s1, s2)]
                        m1n = (m1 & ~(1 << o1)) | (w1_sym << o1)
                        m2n = (m2 & ~(1 << o2)) | (w2_sym << o2)
                        o1n = o1 + d1
                        o2n = o2 + d2
                        if 0 <= o1n < w1 and 0 <= o2n < w2:
                            mat[u] = 1 << enc(qn, o1n, o2n, m1n, m2n)
                        else:
                            mat[u] = 1 << ovf_id

    # Genuine repeated Boolean matrix squaring for A^steps
    pow_mat, sq_rounds = bool_matrix_power_squaring(mat, steps)

    # Encode initial active-zone state
    init_m1 = sum((tape1_init[lo1 + i] & 1) << i for i in range(w1))
    init_m2 = sum((tape2_init[lo2 + i] & 1) << i for i in range(w2))
    o1_0 = p1_0 - lo1
    o2_0 = p2_0 - lo2
    if not (0 <= o1_0 < w1 and 0 <= o2_0 < w2):
        dest_idx = ovf_id
    else:
        c0 = enc(q0, o1_0, o2_0, init_m1, init_m2)
        row = pow_mat[c0]
        assert row.bit_count() == 1
        dest_idx = row.bit_length() - 1

    depth_ub = max(1, math.ceil(math.log2(max(2, steps)))) * (1 + math.ceil(math.log2(max(2, n_tot))))
    if dest_idx == ovf_id:
        return SavitchCompileResult(
            q_final=-1,
            p1_final=-1,
            p2_final=-1,
            active_tape1_final=tuple(-1 for _ in range(w1)),
            active_tape2_final=tuple(-1 for _ in range(w2)),
            w_span=w1 + w2,
            graph_states_N=n_tot,
            squaring_rounds=sq_rounds,
            exact_circuit_depth_ub=depth_ub,
            overflowed=True,
        )

    qf, o1f, o2f, m1f, m2f = dec(dest_idx)
    at1 = tuple((m1f >> i) & 1 for i in range(w1))
    at2 = tuple((m2f >> i) & 1 for i in range(w2))
    return SavitchCompileResult(
        q_final=qf,
        p1_final=lo1 + o1f,
        p2_final=lo2 + o2f,
        active_tape1_final=at1,
        active_tape2_final=at2,
        w_span=w1 + w2,
        graph_states_N=n_tot,
        squaring_rounds=sq_rounds,
        exact_circuit_depth_ub=depth_ub,
        overflowed=False,
    )


# ============================================================================
# 6. Concrete Physical 2-Tape TMs (Pause/Overwrite, Reversals, Narrow-Span,
#    and Live Executable Rule-110 P-Complete Cellular Automaton 2-Tape TM)
# ============================================================================

def build_tm_s5_block() -> TwoTapeTM:
    """2-state binary monotonic 2-tape TM with genuine data-dependent pause + overwrite."""
    delta: Dict[Tuple[int, int, int], Tuple[int, int, int, int, int]] = {
        (0, 0, 0): (0, 1, 0, 1, 1),
        (0, 0, 1): (1, 1, 0, 1, 0),  # pause tape 2 & flip 1->0
        (0, 1, 0): (1, 0, 0, 0, 1),  # pause tape 1 & flip 1->0
        (0, 1, 1): (1, 0, 0, 1, 1),
        (1, 0, 0): (0, 1, 1, 1, 1),
        (1, 0, 1): (0, 1, 1, 0, 1),  # pause tape 1 & flip 0->1
        (1, 1, 0): (1, 0, 1, 1, 1),
        (1, 1, 1): (0, 1, 0, 1, 0),  # pause tape 2 & flip 1->0
    }
    return TwoTapeTM("TM_S5_BLOCK", 2, 2, delta)


def build_tm_mono_pause() -> TwoTapeTM:
    """4-state binary monotonic (r_block = 0) 2-tape TM with data-dependent pauses & overwrites."""
    delta: Dict[Tuple[int, int, int], Tuple[int, int, int, int, int]] = {
        # State 0: main scan; pause & flip tape 1 on (1, 0), tape 2 on (0, 1)
        (0, 0, 0): (1, 1, 0, 1, 1),
        (0, 0, 1): (2, 0, 0, 1, 0),  # pause tape 2 & overwrite 1->0
        (0, 1, 0): (3, 0, 1, 0, 1),  # pause tape 1 & overwrite 1->0
        (0, 1, 1): (1, 0, 1, 1, 1),
        # State 1: alternating scan
        (1, 0, 0): (0, 0, 1, 1, 1),
        (1, 0, 1): (3, 1, 1, 0, 1),  # pause tape 1 & overwrite 0->1
        (1, 1, 0): (2, 1, 0, 1, 0),  # pause tape 2 & overwrite 0->1
        (1, 1, 1): (0, 1, 0, 1, 1),
        # State 2: post-pause tape 2 (reads overwritten sym2!)
        (2, 0, 0): (0, 1, 1, 1, 1),
        (2, 0, 1): (1, 1, 0, 1, 1),
        (2, 1, 0): (3, 0, 1, 0, 1),  # chained pause+overwrite on tape 1
        (2, 1, 1): (0, 0, 0, 1, 1),
        # State 3: post-pause tape 1 (reads overwritten sym1!)
        (3, 0, 0): (1, 1, 1, 1, 1),
        (3, 0, 1): (2, 1, 0, 1, 0),  # chained pause+overwrite on tape 2
        (3, 1, 0): (0, 0, 1, 1, 1),
        (3, 1, 1): (1, 0, 0, 1, 1),
    }
    return TwoTapeTM("TM_MONO_PAUSE", 4, 2, delta)


def build_tm_rev_pause() -> TwoTapeTM:
    """6-state binary 2-tape TM with data-dependent pauses, overwrites, and r_block in {0, 1, 2}.

    Phase 0 (states 0, 1): sweep right (+1) with pauses & overwrites; seeing (1, 1)
      in state 1 enters Phase 1 (reverses tape 1 to -1, r_block >= 1).
    Phase 1 (states 2, 3): tape 1 sweeps left (-1), tape 2 sweeps right (+1) with
      pauses & overwrites; seeing (1, 0) in state 3 enters Phase 2 (reverses tape 1
      back to +1, r_block == 2).
    Phase 2 (states 4, 5): both tapes sweep right (+1) with pauses & overwrites.
    """
    delta: Dict[Tuple[int, int, int], Tuple[int, int, int, int, int]] = {
        # Phase 0 (forward +1, +1)
        (0, 0, 0): (1, 1, 0, 1, 1),
        (0, 0, 1): (0, 1, 0, 1, 0),  # pause+overwrite t2
        (0, 1, 0): (1, 0, 1, 0, 1),  # pause+overwrite t1
        (0, 1, 1): (1, 0, 1, 1, 1),
        (1, 0, 0): (0, 0, 1, 1, 1),
        (1, 0, 1): (0, 1, 1, 0, 1),  # pause+overwrite t1
        (1, 1, 0): (1, 1, 0, 1, 1),
        (1, 1, 1): (2, 0, 0, -1, 1),  # REVERSAL 1 on tape 1!
        # Phase 1 (tape 1 backward -1, tape 2 forward +1)
        (2, 0, 0): (3, 1, 1, -1, 1),
        (2, 0, 1): (2, 1, 0, 0, 1),   # pause+overwrite t1
        (2, 1, 0): (3, 0, 1, -1, 0),  # pause+overwrite t2
        (2, 1, 1): (3, 0, 0, -1, 1),
        (3, 0, 0): (2, 1, 0, -1, 1),
        (3, 0, 1): (2, 0, 1, -1, 1),
        (3, 1, 0): (4, 0, 1, 1, 1),   # REVERSAL 2 on tape 1!
        (3, 1, 1): (2, 1, 0, 0, 1),   # pause t1
        # Phase 2 (both forward +1, +1)
        (4, 0, 0): (5, 1, 1, 1, 1),
        (4, 0, 1): (4, 0, 0, 1, 0),   # pause+overwrite t2
        (4, 1, 0): (5, 0, 1, 0, 1),   # pause+overwrite t1
        (4, 1, 1): (5, 0, 0, 1, 1),
        (5, 0, 0): (4, 0, 1, 1, 1),
        (5, 0, 1): (4, 1, 0, 1, 1),
        (5, 1, 0): (5, 1, 1, 1, 1),
        (5, 1, 1): (4, 0, 1, 1, 1),
    }
    return TwoTapeTM("TM_REV_PAUSE", 6, 2, delta)


def build_tm_narrow_high_rev(w2_width: int) -> TwoTapeTM:
    """4-state binary 2-tape TM with HIGH reversals r_block = Theta(b) confined to narrow span.

    For w1 = 2 (positions {0, 1} relative to lo1) and w2 in {1, 2}:
      - States {0, 1}: head 1 moves right (+1) from offset 0 to 1, flipping/mixing bits.
      - States {2, 3}: head 1 moves left (-1) from offset 1 to 0, flipping/mixing bits.
      - When w2_width == 2, head 2 also bounces back and forth across offsets {0, 1}
        so BOTH heads reverse every single step -> r_block = 2 * (b - 1) = Theta(b)
        while active span is strictly w_span = w1 + w2 in {3, 4}!
      - When w2_width == 1, head 2 stays at offset 0 (mixing tape 2 cell 0 with tape 1)
        while head 1 reverses every single step -> r_block = b - 1 = Theta(b) with
        strict active span w_span = 3!
    """
    d2_fwd = 1 if w2_width == 2 else 0
    d2_bwd = -1 if w2_width == 2 else 0
    delta: Dict[Tuple[int, int, int], Tuple[int, int, int, int, int]] = {}
    for q in range(4):
        moving_fwd = (q in (0, 1))
        d1 = 1 if moving_fwd else -1
        d2 = d2_fwd if moving_fwd else d2_bwd
        for s1 in (0, 1):
            for s2 in (0, 1):
                # Nonlinear state & tape mixing while strictly alternating 0 <-> 1 offsets
                w1 = (s1 ^ s2 ^ (q & 1)) & 1
                w2 = (s2 ^ (s1 & (1 if (q in (0, 3)) else 0)) ^ 1) & 1
                if moving_fwd:
                    # Transition into backward states {2, 3}
                    qn = 2 + ((q ^ s1 ^ (s1 & s2)) & 1)
                else:
                    # Transition into forward states {0, 1}
                    qn = ((q ^ s2 ^ ((1 - s1) & s2)) & 1)
                delta[(q, s1, s2)] = (qn, w1, w2, d1, d2)
    return TwoTapeTM(f"TM_NARROW_HIGH_REV_w{2 + w2_width}", 4, 2, delta)


def rule110_step_bit(left: int, center: int, right: int) -> int:
    """Exact Wolfram Rule-110 transition: (110 >> (4*L + 2*C + R)) & 1."""
    return (110 >> (4 * left + 2 * center + right)) & 1


def simulate_rule110_reference(init_cells: Sequence[int], generations: int) -> List[Tuple[int, ...]]:
    """Direct standalone Rule-110 reference simulator with fixed-0 boundary conditions."""
    cur = list(init_cells)
    w = len(cur)
    history: List[Tuple[int, ...]] = [tuple(cur)]
    for _ in range(generations):
        nxt = [0] * w
        for i in range(w):
            left = cur[i - 1] if i > 0 else 0
            center = cur[i]
            right = cur[i + 1] if i + 1 < w else 0
            nxt[i] = rule110_step_bit(left, center, right)
        cur = nxt
        history.append(tuple(cur))
    return history


def build_rule110_2tape_tm() -> TwoTapeTM:
    """Real constant-size 12-state, 3-symbol ({0, 1, #=2}) 2-tape TM simulating Rule-110.

    Tape layout (width w_ca active cells at indices 1..w_ca, sentinels #=2 at 0 and w_ca+1):
      - Even generations (Tape 1 -> Tape 2, sweeping LEFT-TO-RIGHT +1):
          F_INIT_0 (0): p1=0(#), p2=0(#) -> move p1=+1, p2=0 -> F_INIT_1 (1)
          F_INIT_1 (1): p1=1, p2=0(#) -> read C=s1, move p1=+1, p2=+1 -> F_SCAN(0, C)
          F_SCAN(L, C) (2..5): p1=i+1, p2=i -> read R=(0 if s1==2 else s1),
            write Rule110(L, C, R) to Tape 2 at p2=i;
            if s1 != 2: move p1=+1, p2=+1 -> F_SCAN(C, s1)
            if s1 == 2: move p1=0, p2=+1 (both at right sentinel w_ca+1) -> B_INIT_0 (6)
      - Odd generations (Tape 2 -> Tape 1, sweeping RIGHT-TO-LEFT -1):
          B_INIT_0 (6): p1=w_ca+1(#), p2=w_ca+1(#) -> move p1=0, p2=-1 -> B_INIT_1 (7)
          B_INIT_1 (7): p1=w_ca+1(#), p2=w_ca -> read C=s2, move p1=-1, p2=-1 -> B_SCAN(C, 0)
          B_SCAN(C, R) (8..11): p1=i, p2=i-1 -> read L=(0 if s2==2 else s2),
            write Rule110(L, C, R) to Tape 1 at p1=i;
            if s2 != 2: move p1=-1, p2=-1 -> B_SCAN(s2, C)
            if s2 == 2: move p1=-1, p2=0 (both at left sentinel 0) -> F_INIT_0 (0)

    Exact step count per generation: w_ca + 2.
    For t_ca = w_ca generations:
      - steps = w_ca * (w_ca + 2) = Theta(w_ca^2) = Theta(b)
      - r_block = 2 * (w_ca - 1) = Theta(sqrt(b))
      - w_span = 2 * (w_ca + 2) = Theta(sqrt(b))
    """
    F_INIT_0 = 0
    F_INIT_1 = 1
    B_INIT_0 = 6
    B_INIT_1 = 7

    def f_scan(left: int, center: int) -> int:
        return 2 + 2 * left + center

    def b_scan(center: int, right: int) -> int:
        return 8 + 2 * center + right

    delta: Dict[Tuple[int, int, int], Tuple[int, int, int, int, int]] = {}
    # Default safe self-loops for unreachable combinations
    for q in range(12):
        for s1 in range(3):
            for s2 in range(3):
                delta[(q, s1, s2)] = (q, s1, s2, 0, 0)

    # Forward sweep (Tape 1 -> Tape 2)
    for s2 in range(3):
        delta[(F_INIT_0, 2, s2)] = (F_INIT_1, 2, s2, 1, 0)
    for s1 in (0, 1):
        for s2 in range(3):
            delta[(F_INIT_1, s1, s2)] = (f_scan(0, s1), s1, s2, 1, 1)
    for left in (0, 1):
        for center in (0, 1):
            q = f_scan(left, center)
            for s1 in range(3):
                right = 0 if s1 == 2 else s1
                out_bit = rule110_step_bit(left, center, right)
                for s2 in range(3):
                    if s1 == 2:
                        delta[(q, s1, s2)] = (B_INIT_0, 2, out_bit, 0, 1)
                    else:
                        delta[(q, s1, s2)] = (f_scan(center, s1), s1, out_bit, 1, 1)

    # Backward sweep (Tape 2 -> Tape 1)
    for s1 in range(3):
        delta[(B_INIT_0, s1, 2)] = (B_INIT_1, s1, 2, 0, -1)
    for s1 in range(3):
        for s2 in (0, 1):
            delta[(B_INIT_1, s1, s2)] = (b_scan(s2, 0), s1, s2, -1, -1)
    for center in (0, 1):
        for right in (0, 1):
            q = b_scan(center, right)
            for s2 in range(3):
                left = 0 if s2 == 2 else s2
                out_bit = rule110_step_bit(left, center, right)
                for s1 in range(3):
                    if s2 == 2:
                        delta[(q, s1, s2)] = (F_INIT_0, out_bit, 2, -1, 0)
                    else:
                        delta[(q, s1, s2)] = (b_scan(s2, center), out_bit, s2, -1, -1)

    return TwoTapeTM("TM_RULE110_2TAPE", 12, 3, delta)


# ============================================================================
# 7. Exp 25A: Live 2-Tape TM Compilers + Live S_5 Block + Rule-110 Witness
# ============================================================================

def run_exp25a() -> Dict[str, object]:
    """Run Exp 25A: Compilers 1 & 2, live zero-memo S_5 evaluation, and Rule-110 witness."""
    t0 = time.perf_counter()
    matmul_xval = verify_bool_matmul_equivalence()

    # ------------------------------------------------------------------
    # 25A.1 Compiler 1 (1DFA(2)): r_block = 0 (exhaustive b=4, stress b=8,12)
    #                             and r_block in {0, 1, 2} (stress b=10,14)
    # ------------------------------------------------------------------
    tm_s5 = build_tm_s5_block()
    c1_b4_matches = 0
    c1_b4_with_pause_ow = 0
    c1_b4_max_states = 0
    c1_b4_depth = 0
    for x_int in range(16):
        x_t = [(x_int >> i) & 1 for i in range(4)] + [0]
        for y_int in range(16):
            y_t = [(y_int >> i) & 1 for i in range(4)] + [0]
            ref, _ = tm_s5.run(x_t, y_t, steps=4)
            comp = compile_and_eval_1dfa2_block(tm_s5, x_t, y_t, steps=4)
            assert ref.r_block == 0
            assert comp.sweeps_executed == 1
            assert comp.q_final == ref.q_final
            assert comp.p1_final == ref.p1_final and comp.p2_final == ref.p2_final
            assert comp.tape1_final == ref.tape1_final and comp.tape2_final == ref.tape2_final
            c1_b4_matches += 1
            if ref.overwrite_while_paused_steps > 0:
                c1_b4_with_pause_ow += 1
            c1_b4_max_states = max(c1_b4_max_states, comp.max_config_graph_states)
            c1_b4_depth = max(c1_b4_depth, comp.exact_circuit_depth_ub)
    assert c1_b4_matches == 256 and c1_b4_with_pause_ow > 150

    tm_mono = build_tm_mono_pause()
    rng = random.Random(25100)
    mono_summaries: List[Dict[str, object]] = []
    for b_steps, n_trials in ((8, 128), (12, 64)):
        exact_cnt = 0
        desync_cnt = 0
        ow_pause_cnt = 0
        max_n = 0
        max_d = 0
        for _ in range(n_trials):
            x_t = [rng.randint(0, 1) for _ in range(b_steps + 1)]
            y_t = [rng.randint(0, 1) for _ in range(b_steps + 1)]
            ref, _ = tm_mono.run(x_t, y_t, steps=b_steps)
            comp = compile_and_eval_1dfa2_block(tm_mono, x_t, y_t, steps=b_steps)
            assert ref.r_block == 0
            assert comp.sweeps_executed == 1
            assert (comp.q_final, comp.p1_final, comp.p2_final, comp.tape1_final, comp.tape2_final) == (
                ref.q_final, ref.p1_final, ref.p2_final, ref.tape1_final, ref.tape2_final
            )
            exact_cnt += 1
            if ref.p1_final != ref.p2_final:
                desync_cnt += 1
            if ref.overwrite_while_paused_steps > 0:
                ow_pause_cnt += 1
            max_n = max(max_n, comp.max_config_graph_states)
            max_d = max(max_d, comp.exact_circuit_depth_ub)
        assert exact_cnt == n_trials and desync_cnt > 0 and ow_pause_cnt > 0
        mono_summaries.append({
            "tm": tm_mono.name,
            "b_steps": b_steps,
            "trials": n_trials,
            "bit_exact_matches": exact_cnt,
            "r_block": 0,
            "desynchronized_head_trials": desync_cnt,
            "overwrite_while_paused_trials": ow_pause_cnt,
            "max_1dfa2_states_N": max_n,
            "exact_squaring_depth_ub": max_d,
        })

    # Reversal-bearing data-dependent TM_REV_PAUSE (r_block = 0, 1, 2!)
    tm_rev = build_tm_rev_pause()
    rev_summaries: List[Dict[str, object]] = []
    for b_steps, n_trials in ((8, 128), (10, 64)):
        exact_cnt = 0
        rev_hist: Dict[int, int] = {0: 0, 1: 0, 2: 0}
        max_sweeps = 0
        max_n = 0
        for _ in range(n_trials):
            # Pad tape 1 on the left so backward sweeps stay strictly in-bounds
            pad = b_steps
            x_t = [rng.randint(0, 1) for _ in range(2 * b_steps + 2)]
            y_t = [rng.randint(0, 1) for _ in range(b_steps + 2)]
            ref, _ = tm_rev.run(x_t, y_t, steps=b_steps, q0=0, p1_0=pad, p2_0=0)
            comp = compile_and_eval_1dfa2_block(tm_rev, x_t, y_t, steps=b_steps, q0=0, p1_0=pad, p2_0=0)
            assert (comp.q_final, comp.p1_final, comp.p2_final, comp.tape1_final, comp.tape2_final) == (
                ref.q_final, ref.p1_final, ref.p2_final, ref.tape1_final, ref.tape2_final
            )
            assert comp.sweeps_executed <= ref.r_block + 1
            exact_cnt += 1
            rev_hist[ref.r_block] = rev_hist.get(ref.r_block, 0) + 1
            max_sweeps = max(max_sweeps, comp.sweeps_executed)
            max_n = max(max_n, comp.max_config_graph_states)
        assert exact_cnt == n_trials
        assert rev_hist.get(0, 0) > 0 and rev_hist.get(1, 0) > 0 and rev_hist.get(2, 0) > 0
        rev_summaries.append({
            "tm": tm_rev.name,
            "b_steps": b_steps,
            "trials": n_trials,
            "bit_exact_matches": exact_cnt,
            "r_block_distribution": {str(k): v for k, v in sorted(rev_hist.items())},
            "max_sweeps_executed": max_sweeps,
            "all_trials_satisfy_sweeps_le_r_plus_1": True,
            "max_1dfa2_states_N": max_n,
        })

    # ------------------------------------------------------------------
    # 25A.2 Live Zero-Memo S_5 Group-Catalytic Evaluation of Compiled 1DFA(2) Block
    # ------------------------------------------------------------------
    s5 = S5GroupAlgebra()
    sym_compiled = build_symbolic_1dfa2_squaring_circuit_b4(tm_s5)
    q1_circ: CircNode = sym_compiled["circuit"]  # type: ignore[assignment]

    s5_256_exact = 0
    s5_256_restored = 0
    s5_256_mutated = 0
    s5_ones = 0
    s5_zeros = 0
    peak_clean_stack = 0
    ops_fwd_sample = 0
    wit_one: Optional[Tuple[List[int], List[int]]] = None
    wit_zero: Optional[Tuple[List[int], List[int]]] = None

    for x_int in range(16):
        x_bits = [(x_int >> i) & 1 for i in range(4)] + [0]
        for y_int in range(16):
            y_bits = [(y_int >> i) & 1 for i in range(4)] + [0]
            ref, _ = tm_s5.run(x_bits, y_bits, steps=4)
            # Rotate dirty initial tau_0 across S_5!
            tau_0 = ((x_int * 17 + y_int * 7 + 13) % 119) + 1
            ev = eval_circuit_s5_live_no_memo(s5, q1_circ, x_bits, y_bits, tau_0, s5.sigma_out)
            assert int(ev["decoded_bit"]) == ref.q_final
            assert bool(ev["tau_restored_exact"])
            assert bool(ev["mid_run_mutated"])
            s5_256_exact += 1
            s5_256_restored += 1
            s5_256_mutated += 1
            peak_clean_stack = max(peak_clean_stack, int(ev["peak_clean_stack_bits"]))
            ops_fwd_sample = int(ev["s5_ops_forward"])
            if ref.q_final == 1:
                s5_ones += 1
                if wit_one is None and ref.overwrite_while_paused_steps > 0:
                    wit_one = (x_bits, y_bits)
            else:
                s5_zeros += 1
                if wit_zero is None and ref.overwrite_while_paused_steps > 0:
                    wit_zero = (x_bits, y_bits)

    assert s5_256_exact == 256 and s5_256_restored == 256 and s5_256_mutated == 256
    assert s5_ones > 0 and s5_zeros > 0 and wit_one is not None and wit_zero is not None

    # Exhaustive 120/120 dirty initial tau_0 in S_5 restoration on BOTH f = 1 and f = 0 witnesses
    tau120_one_ok = 0
    tau120_zero_ok = 0
    for tau_0 in range(120):
        ev1 = eval_circuit_s5_live_no_memo(s5, q1_circ, wit_one[0], wit_one[1], tau_0, s5.sigma_out)
        assert int(ev1["decoded_bit"]) == 1 and bool(ev1["tau_restored_exact"]) and bool(ev1["mid_run_mutated"])
        tau120_one_ok += 1
        ev0 = eval_circuit_s5_live_no_memo(s5, q1_circ, wit_zero[0], wit_zero[1], tau_0, s5.sigma_out)
        assert int(ev0["decoded_bit"]) == 0 and bool(ev0["tau_restored_exact"]) and bool(ev0["mid_run_mutated"])
        tau120_zero_ok += 1
    assert tau120_one_ok == 120 and tau120_zero_ok == 120

    # ------------------------------------------------------------------
    # 25A.3 Compiler 2 (Savitch Narrow-Active-Span Squaring, w_span in {3, 4}, b in {32, 64})
    # ------------------------------------------------------------------
    savitch_summaries: List[Dict[str, object]] = []
    for w2_width in (1, 2):
        w1_width = 2
        w_span = w1_width + w2_width
        tm_nar = build_tm_narrow_high_rev(w2_width)
        for b_steps in (32, 64):
            total_init = 4 * (1 << w1_width) * (1 << w2_width)
            exact_cnt = 0
            min_rev = 10**9
            max_rev = 0
            graph_n = 0
            sq_rounds = 0
            depth_ub = 0
            outer_untouched_ok = True
            for q0 in range(4):
                for m1 in range(1 << w1_width):
                    for m2 in range(1 << w2_width):
                        # Embed active zone at offset lo1=2, lo2=2 surrounded by sentinel pattern [1, 0, ..., 0, 1]
                        t1_init = [1, 0] + [(m1 >> i) & 1 for i in range(w1_width)] + [0, 1]
                        t2_init = [0, 1] + [(m2 >> i) & 1 for i in range(w2_width)] + [1, 0]
                        p1_0 = 2 if q0 in (0, 1) else 3
                        p2_0 = (2 if q0 in (0, 1) else 3) if w2_width == 2 else 2
                        ref, _ = tm_nar.run(t1_init, t2_init, steps=b_steps, q0=q0, p1_0=p1_0, p2_0=p2_0)
                        comp = compile_and_eval_savitch_narrow_span(
                            tm_nar, t1_init, t2_init, steps=b_steps,
                            lo1=2, w1=w1_width, lo2=2, w2=w2_width,
                            q0=q0, p1_0=p1_0, p2_0=p2_0,
                        )
                        assert not comp.overflowed
                        assert ref.w_span == w_span
                        assert comp.q_final == ref.q_final
                        assert comp.p1_final == ref.p1_final and comp.p2_final == ref.p2_final
                        assert comp.active_tape1_final == ref.tape1_final[2:2 + w1_width]
                        assert comp.active_tape2_final == ref.tape2_final[2:2 + w2_width]
                        if (
                            ref.tape1_final[:2] != (1, 0)
                            or ref.tape1_final[2 + w1_width:] != (0, 1)
                            or ref.tape2_final[:2] != (0, 1)
                            or ref.tape2_final[2 + w2_width:] != (1, 0)
                        ):
                            outer_untouched_ok = False
                        exact_cnt += 1
                        min_rev = min(min_rev, ref.r_block)
                        max_rev = max(max_rev, ref.r_block)
                        graph_n = comp.graph_states_N
                        sq_rounds = comp.squaring_rounds
                        depth_ub = comp.exact_circuit_depth_ub
            assert exact_cnt == total_init and outer_untouched_ok
            assert min_rev >= b_steps - 1  # Strictly r_block = Theta(b)!
            c1_would_pay = (min_rev + 1) * (math.ceil(math.log2(b_steps)) ** 2)
            savitch_summaries.append({
                "tm": tm_nar.name,
                "w1": w1_width,
                "w2": w2_width,
                "w_span": w_span,
                "b_steps": b_steps,
                "exhaustive_initial_states": total_init,
                "bit_exact_matches": exact_cnt,
                "outer_inactive_tape_untouched": outer_untouched_ok,
                "r_block_min": min_rev,
                "r_block_max": max_rev,
                "active_graph_states_N": graph_n,
                "squaring_rounds": sq_rounds,
                "savitch_depth_d2_ub": depth_ub,
                "compiler1_reversal_depth_would_be": c1_would_pay,
                "savitch_strictly_beats_compiler1": (depth_ub < c1_would_pay),
            })

    # ------------------------------------------------------------------
    # 25A.4 Live Converse Witness: Real Executable 2-Tape TM Simulating Rule-110
    # ------------------------------------------------------------------
    tm_r110 = build_rule110_2tape_tm()
    r110_rows: List[Dict[str, object]] = []
    for w_ca in (4, 8, 16, 32):
        t_ca = w_ca
        # 4 distinct non-trivial initial patterns per width
        patterns: List[Tuple[str, List[int]]] = [
            ("right_seed", [0] * (w_ca - 1) + [1]),
            ("alternating", [i & 1 for i in range(w_ca)]),
            ("glider_block", [(1 if (i % 5 in (0, 2, 3)) else 0) for i in range(w_ca)]),
            ("pseudorandom", [random.Random(25110 + w_ca).randint(0, 1) for _ in range(w_ca)]),
        ]
        all_gen_exact = True
        exact_steps = 0
        exact_r_block = 0
        exact_w_span = 0
        final_digest_samples: List[str] = []

        for pat_name, init_cells in patterns:
            ref_hist = simulate_rule110_reference(init_cells, t_ca)
            t1_0 = [2] + list(init_cells) + [2]
            t2_0 = [2] + [0] * w_ca + [2]
            # Verify EVERY generation g = 1..t_ca bit-for-bit!
            for g in range(1, t_ca + 1):
                steps_g = g * (w_ca + 2)
                run_g, _ = tm_r110.run(t1_0, t2_0, steps=steps_g, q0=0, p1_0=0, p2_0=0)
                active_tape = run_g.tape2_final[1:w_ca + 1] if (g % 2 == 1) else run_g.tape1_final[1:w_ca + 1]
                if active_tape != ref_hist[g]:
                    all_gen_exact = False
                if g == t_ca:
                    exact_steps = run_g.steps
                    exact_r_block = run_g.r_block
                    exact_w_span = run_g.w_span
                    final_digest_samples.append(
                        f"{pat_name}:{''.join(str(b) for b in active_tape)}"
                    )
        assert all_gen_exact
        assert exact_steps == w_ca * (w_ca + 2)
        assert exact_r_block == 2 * (w_ca - 1)
        assert exact_w_span == 2 * (w_ca + 2)
        r110_rows.append({
            "w_ca": w_ca,
            "t_ca": t_ca,
            "patterns_tested": len(patterns),
            "all_generations_1_to_t_ca_bit_exact": all_gen_exact,
            "exact_tm_steps_b": exact_steps,
            "exact_r_block": exact_r_block,
            "exact_w_span": exact_w_span,
            "min_r_block_w_span": min(exact_r_block, exact_w_span),
            "ratio_steps_over_w_sq": round(exact_steps / (w_ca * w_ca), 4),
            "ratio_r_block_over_sqrt_b": round(exact_r_block / math.sqrt(exact_steps), 4),
            "ratio_w_span_over_sqrt_b": round(exact_w_span / math.sqrt(exact_steps), 4),
            "final_generation_samples": final_digest_samples,
        })

    return {
        "status": "PASS",
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "bool_matmul_cross_validation": matmul_xval,
        "compiler1_1dfa2_few_reversals": {
            "bound": "d_1(b) <= O((r_block + 1) * (log b)^2)",
            "state_tuple": "(q, p_1, p_2, sym_1, sym_2) + REV_ABSORB (size O(|Q| * |Sigma|^2 * b^2))",
            "b4_exhaustive_TM_S5_BLOCK": {
                "pairs_tested": 256,
                "bit_exact_matches": c1_b4_matches,
                "pairs_with_pause_and_overwrite": c1_b4_with_pause_ow,
                "max_1dfa2_states_N": c1_b4_max_states,
                "exact_squaring_depth_ub": c1_b4_depth,
            },
            "r_block_0_monotonic_pause_stress": mono_summaries,
            "r_block_0_1_2_data_dependent_reversal_stress": rev_summaries,
            "all_compiler1_checks_100pct_bit_exact": True,
        },
        "live_zero_memo_s5_compiled_block_eval": {
            "tm": tm_s5.name,
            "b_steps": 4,
            "runtime_dag_memoization_used": False,
            "shared_dirty_register_bits": 7,
            "S5_order": 120,
            "reach_sizes_t0_to_t4": sym_compiled["reach_sizes_t0_to_t4"],
            "and_commutator_depth": sym_compiled["and_commutator_depth"],
            "standard_fanin2_circuit_depth": sym_compiled["standard_fanin2_circuit_depth"],
            "s5_ops_forward_per_eval": ops_fwd_sample,
            "peak_clean_stack_bits": peak_clean_stack,
            "exhaustive_256_xy_exact": s5_256_exact,
            "exhaustive_256_tau_restored": s5_256_restored,
            "exhaustive_256_mid_run_mutated": s5_256_mutated,
            "output_balance_256": {"ones": s5_ones, "zeros": s5_zeros},
            "exhaustive_120_tau0_on_f1_pause_overwrite_witness": tau120_one_ok,
            "exhaustive_120_tau0_on_f0_pause_overwrite_witness": tau120_zero_ok,
            "all_s5_checks_exact_and_restored": True,
        },
        "compiler2_savitch_narrow_span": {
            "bound": "d_2(b) <= O(w_span * log b)",
            "state_tuple": "(q, p_1, p_2, active_tape1, active_tape2) (size N <= |Q| * w_span^2 * |Sigma|^{w_span} = 2^{O(w_span)})",
            "cases": savitch_summaries,
            "all_compiler2_checks_100pct_bit_exact": True,
        },
        "live_rule110_converse_witness": {
            "tm": tm_r110.name,
            "num_states_Q": tm_r110.num_states,
            "alphabet_Sigma": "{0, 1, #=2}",
            "rule110_truth_table_0_to_7": [rule110_step_bit((i >> 2) & 1, (i >> 1) & 1, i & 1) for i in range(8)],
            "exact_scaling_formulas": {
                "steps_b": "w_ca * (w_ca + 2) = Theta(w_ca^2)",
                "r_block": "2 * (w_ca - 1) = Theta(sqrt(b))",
                "w_span": "2 * (w_ca + 2) = Theta(sqrt(b))",
                "causal_depth": "t_ca = w_ca = Theta(sqrt(b)) (P-complete CA)",
            },
            "widths_verified": r110_rows,
            "all_widths_all_generations_100pct_bit_exact": True,
        },
    }


# ============================================================================
# 8. Exp 25B: 3/3 Mandatory Negative Controls (NC1..NC3)
# ============================================================================

def naive_fixed_position_sync_prefix(
    tm: TwoTapeTM,
    tape1_init: Sequence[int],
    tape2_init: Sequence[int],
    steps: int,
    q0: int = 0,
) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
    """NC1 naive O(log b) fixed-position synchronized parallel prefix simulator.

    Assumes both heads advance obliviously at speed +1 every step (p1(t) = p2(t) = t),
    composing |Q| x |Q| per-step transition matrices M_t(x[t], y[t]) in O(log b) depth
    and ignoring data-dependent head pauses (d_i == 0).
    """
    q = q0
    t1 = list(tape1_init)
    t2 = list(tape2_init)
    for t in range(steps):
        s1 = t1[t]
        s2 = t2[t]
        qn, w1, w2, _d1, _d2 = tm.delta[(q, s1, s2)]
        t1[t] = w1
        t2[t] = w2
        q = qn
    return q, tuple(t1), tuple(t2)


def _regime_a_superblock_space(log2_T: int, B: int, r_B: int, w_B: int) -> Tuple[int, int, int, int]:
    """Exact Regime A (unrestricted L = 1) superblock S_5 chaining space in bits."""
    T = 1 << log2_T
    lb = max(1, math.ceil(math.log2(max(2, B))))
    d1 = (r_B + 1) * lb * (2 * lb + 4)
    d2 = lb * (w_B + 2 * math.ceil(math.log2(max(2, w_B))) + 4)
    d_eff = min(d1, d2)
    blocks = math.ceil(T / B)
    s_bits = blocks * (2 * d_eff + 2 * log2_T) + 7
    return s_bits, d1, d2, d_eff


def run_exp25b() -> Dict[str, object]:
    """Run Exp 25B: ALL 3/3 mandatory negative controls (NC1, NC2a+NC2b, NC3a+NC3b)."""
    t0 = time.perf_counter()
    tm_mono = build_tm_mono_pause()
    rng = random.Random(25200)

    # ------------------------------------------------------------------
    # NC1: Data-dependent head pause breaks naive O(log b) fixed-position prefix
    # ------------------------------------------------------------------
    nc1_by_b: List[Dict[str, object]] = []
    nc1_witness: Optional[Dict[str, object]] = None
    for b_steps, n_trials in ((8, 128), (12, 64)):
        naive_fail_any = 0
        naive_fail_q = 0
        naive_fail_tape = 0
        exact_1dfa2_ok = 0
        for _ in range(n_trials):
            x_t = [rng.randint(0, 1) for _ in range(b_steps + 1)]
            y_t = [rng.randint(0, 1) for _ in range(b_steps + 1)]
            ref, _ = tm_mono.run(x_t, y_t, steps=b_steps)
            comp = compile_and_eval_1dfa2_block(tm_mono, x_t, y_t, steps=b_steps)
            assert (comp.q_final, comp.tape1_final, comp.tape2_final) == (
                ref.q_final, ref.tape1_final, ref.tape2_final
            )
            exact_1dfa2_ok += 1
            nq, nt1, nt2 = naive_fixed_position_sync_prefix(tm_mono, x_t, y_t, steps=b_steps)
            q_bad = (nq != ref.q_final)
            t_bad = (nt1 != ref.tape1_final or nt2 != ref.tape2_final)
            if q_bad:
                naive_fail_q += 1
            if t_bad:
                naive_fail_tape += 1
            if q_bad or t_bad:
                naive_fail_any += 1
                if nc1_witness is None and q_bad and t_bad and ref.p1_final != ref.p2_final:
                    nc1_witness = {
                        "b_steps": b_steps,
                        "tape1_init": x_t,
                        "tape2_init": y_t,
                        "true_tm_q_final": ref.q_final,
                        "true_tm_heads": [ref.p1_final, ref.p2_final],
                        "naive_sync_q_final": nq,
                        "naive_sync_assumed_heads": [b_steps, b_steps],
                        "true_tape1_final": list(ref.tape1_final),
                        "naive_tape1_final": list(nt1),
                        "exact_1dfa2_q_final": comp.q_final,
                        "exact_1dfa2_matches_true": True,
                    }
        assert exact_1dfa2_ok == n_trials and naive_fail_any > n_trials // 2 and naive_fail_q > 0
        nc1_by_b.append({
            "b_steps": b_steps,
            "trials": n_trials,
            "exact_1dfa2_accuracy": f"{exact_1dfa2_ok}/{n_trials}",
            "naive_sync_failures_any": naive_fail_any,
            "naive_sync_failures_q_final": naive_fail_q,
            "naive_sync_failures_tape": naive_fail_tape,
            "naive_sync_failure_rate": round(naive_fail_any / n_trials, 4),
        })
    assert nc1_witness is not None

    # ------------------------------------------------------------------
    # NC2a: Dropping (sym_1, sym_2) from 1DFA(2) on pausing-and-overwriting TM
    # ------------------------------------------------------------------
    nc2a_trials = 128
    nc2a_fail_any = 0
    nc2a_fail_q = 0
    nc2a_fail_tape = 0
    nc2a_witness: Optional[Dict[str, object]] = None
    for _ in range(nc2a_trials):
        x_t = [rng.randint(0, 1) for _ in range(9)]
        y_t = [rng.randint(0, 1) for _ in range(9)]
        ref, _ = tm_mono.run(x_t, y_t, steps=8)
        good = compile_and_eval_1dfa2_block(tm_mono, x_t, y_t, steps=8, drop_sym_state_bug=False)
        bad = compile_and_eval_1dfa2_block(tm_mono, x_t, y_t, steps=8, drop_sym_state_bug=True)
        assert (good.q_final, good.tape1_final, good.tape2_final) == (
            ref.q_final, ref.tape1_final, ref.tape2_final
        )
        q_bad = (bad.q_final != ref.q_final)
        t_bad = (bad.tape1_final != ref.tape1_final or bad.tape2_final != ref.tape2_final)
        if q_bad:
            nc2a_fail_q += 1
        if t_bad:
            nc2a_fail_tape += 1
        if q_bad or t_bad:
            nc2a_fail_any += 1
            if nc2a_witness is None and q_bad and t_bad:
                nc2a_witness = {
                    "b_steps": 8,
                    "tape1_init": x_t,
                    "tape2_init": y_t,
                    "overwrite_while_paused_steps": ref.overwrite_while_paused_steps,
                    "true_q_final": ref.q_final,
                    "crippled_no_sym_q_final": bad.q_final,
                    "true_tape1_final": list(ref.tape1_final),
                    "crippled_no_sym_tape1_final": list(bad.tape1_final),
                    "full_5tuple_1dfa2_exact": True,
                }
    assert nc2a_fail_any > 100 and nc2a_fail_q > 0 and nc2a_witness is not None

    # ------------------------------------------------------------------
    # NC2b: Dropping 1 active cell from w_span (4 -> 3) in Savitch Compiler 2
    # ------------------------------------------------------------------
    tm_nar4 = build_tm_narrow_high_rev(w2_width=2)
    nc2b_trials = 64
    nc2b_fail_cnt = 0
    nc2b_witness: Optional[Dict[str, object]] = None
    for q0 in range(4):
        for m1 in range(4):
            for m2 in range(4):
                t1_init = [1, 0, m1 & 1, (m1 >> 1) & 1, 0, 1]
                t2_init = [0, 1, m2 & 1, (m2 >> 1) & 1, 1, 0]
                p1_0 = 2 if q0 in (0, 1) else 3
                p2_0 = 2 if q0 in (0, 1) else 3
                ref, _ = tm_nar4.run(t1_init, t2_init, steps=32, q0=q0, p1_0=p1_0, p2_0=p2_0)
                good = compile_and_eval_savitch_narrow_span(
                    tm_nar4, t1_init, t2_init, steps=32,
                    lo1=2, w1=2, lo2=2, w2=2, q0=q0, p1_0=p1_0, p2_0=p2_0,
                )
                # Drop 1 active cell (w2: 2 -> 1, tracking only w_span - 1 = 3 cells!)
                bad = compile_and_eval_savitch_narrow_span(
                    tm_nar4, t1_init, t2_init, steps=32,
                    lo1=2, w1=2, lo2=2, w2=1, q0=q0, p1_0=p1_0, p2_0=p2_0,
                )
                assert not good.overflowed and good.q_final == ref.q_final
                assert bad.overflowed or bad.q_final != ref.q_final
                nc2b_fail_cnt += 1
                if nc2b_witness is None:
                    nc2b_witness = {
                        "b_steps": 32,
                        "true_w_span": 4,
                        "crippled_w_span": 3,
                        "q0": q0,
                        "true_q_final": ref.q_final,
                        "true_active_t1": list(ref.tape1_final[2:4]),
                        "true_active_t2": list(ref.tape2_final[2:4]),
                        "crippled_overflowed": bad.overflowed,
                        "crippled_q_final": bad.q_final,
                    }
    assert nc2b_fail_cnt == nc2b_trials and nc2b_witness is not None

    # ------------------------------------------------------------------
    # NC3a: Explicit L = 1 Unrestricted Counterexample
    #       (r_block = 1 every b_0 = floor(T^{2/5}) steps, net advance +b_0/2 ->
    #        R_total = T / b_0 = T^{3/5} >> T^{1/2}, w_B = Theta(B))
    # ------------------------------------------------------------------
    nc3a_rows: List[Dict[str, object]] = []
    for log2_T in (40, 48, 56, 64):
        T = 1 << log2_T
        W = math.sqrt(T * log2_T)
        b0 = max(2, int(T ** 0.4))
        R_total = T // b0
        # Sweep ALL dyadic superblock sizes B = 2^k (k = 1..log2_T) plus B = b0
        cand_Bs = sorted(set([1 << k for k in range(1, log2_T + 1)] + [b0]))
        min_S = None
        best_B = 0
        invariance_samples: List[Dict[str, object]] = []
        for B in cand_Bs:
            # In any B-step window: reversals r_B = floor(B / b0) (at least 1 for B >= b0),
            # active span w_B = max(1, B // 3) (advances net +b0/2 every 1.5*b0 steps).
            r_B = B // b0
            w_B = max(1, B // 3)
            s_bits, d1, d2, d_eff = _regime_a_superblock_space(log2_T, B, r_B, w_B)
            # Exact algebraic scale-invariance: (B // b0) + 1 > B / b0 strictly,
            # so ceil(T / B) * (r_B + 1) >= (T / B) * (B / b0) = T / b0 >= R_total for EVERY B!
            prod_inv = math.ceil(T / B) * (r_B + 1)
            assert prod_inv >= R_total
            if min_S is None or s_bits < min_S:
                min_S = s_bits
                best_B = B
            if B in (b0, 1 << (log2_T // 2), 1 << (log2_T - 4), T):
                invariance_samples.append({
                    "B": B,
                    "r_B": r_B,
                    "w_B": w_B,
                    "blocks_T_div_B": math.ceil(T / B),
                    "blocks_times_rB_plus_1": prod_inv,
                    "S_real_bits": s_bits,
                    "ratio_vs_williams": round(s_bits / W, 4),
                })
        assert min_S is not None and min_S > W
        nc3a_rows.append({
            "log2_T": log2_T,
            "b0_floor_T_2_5": b0,
            "R_total_T_3_5": R_total,
            "williams_bits": round(W, 1),
            "num_B_tested": len(cand_Bs),
            "best_B": best_B,
            "min_S_real_over_all_B": min_S,
            "min_ratio_vs_williams_over_all_B": round(min_S / W, 4),
            "exceeds_williams_for_EVERY_B": True,
            "scale_invariance_samples": invariance_samples,
        })

    # ------------------------------------------------------------------
    # NC3b: Rule-110 Invariance Guard
    #       (1) (T / B) * sqrt(B) = T / sqrt(B) >= sqrt(T) for EVERY B in [1, T]
    #       (2) Fixed single Rule-110 TM (w_ca = t_ca = sqrt(T)) pays > W for EVERY B in [1, T]
    # ------------------------------------------------------------------
    nc3b_rows: List[Dict[str, object]] = []
    for log2_T in (40, 48, 56, 64):
        T = 1 << log2_T
        sqrt_T = 1 << (log2_T // 2)
        W = math.sqrt(T * log2_T)
        cand_Bs = [1 << k for k in range(1, log2_T + 1)]

        # Check 1: per-block w = t = sqrt(B) formula (T / B) * sqrt(B) = T / sqrt(B) >= sqrt(T)
        min_t_div_sqrtB = min(T / math.sqrt(B) for B in cand_Bs)
        assert min_t_div_sqrtB >= sqrt_T - 1e-6

        # Check 2: single FIXED Rule-110 TM (w_ca = t_ca = sqrt(T)) evaluated at EVERY simulator B
        min_S_fixed = None
        best_B_fixed = 0
        for B in cand_Bs:
            if B <= sqrt_T:
                # Inside one sweep: r_B = 0 or 1, w_B = B
                r_B = 0
                w_B = B
            else:
                # Spans B / sqrt(T) sweeps of width sqrt(T)
                r_B = 2 * max(1, B // sqrt_T)
                w_B = 2 * sqrt_T
            s_bits, _, _, _ = _regime_a_superblock_space(log2_T, B, r_B, w_B)
            if min_S_fixed is None or s_bits < min_S_fixed:
                min_S_fixed = s_bits
                best_B_fixed = B
        assert min_S_fixed is not None and min_S_fixed > W
        nc3b_rows.append({
            "log2_T": log2_T,
            "sqrt_T": sqrt_T,
            "williams_bits": round(W, 1),
            "num_B_tested": len(cand_Bs),
            "min_T_div_sqrtB_over_all_B": round(min_t_div_sqrtB, 1),
            "exact_T_div_sqrtB_ge_sqrtT_all_B": (min_t_div_sqrtB >= sqrt_T - 1e-6),
            "fixed_rule110_best_B": best_B_fixed,
            "fixed_rule110_min_S_real_over_all_B": min_S_fixed,
            "fixed_rule110_min_ratio_vs_williams": round(min_S_fixed / W, 4),
            "exceeds_williams_for_EVERY_B": True,
        })

    return {
        "status": "PASS",
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "all_3_of_3_negative_controls_triggered": True,
        "NC1_data_dependent_pause_breaks_naive_sync_prefix": {
            "triggered": True,
            "conclusion": (
                "Naive O(log b) fixed-position synchronized parallel prefix (p1(t)=p2(t)=t) "
                "fails massively under data-dependent head pauses, proving the O(b^2) 1DFA(2) "
                "configuration graph (O((log b)^2) depth) is strictly necessary."
            ),
            "by_b": nc1_by_b,
            "explicit_witness": nc1_witness,
        },
        "NC2_dropping_sym_state_or_active_cell_corrupts_output": {
            "triggered": True,
            "NC2a_drop_sym1_sym2_from_1dfa2_on_pause_overwrite": {
                "triggered": True,
                "trials": nc2a_trials,
                "corrupted_any": nc2a_fail_any,
                "corrupted_q_final": nc2a_fail_q,
                "corrupted_tape": nc2a_fail_tape,
                "corruption_rate": round(nc2a_fail_any / nc2a_trials, 4),
                "explicit_witness": nc2a_witness,
            },
            "NC2b_drop_1_active_cell_from_savitch_w_span": {
                "triggered": True,
                "trials": nc2b_trials,
                "corrupted_count": nc2b_fail_cnt,
                "corruption_rate": 1.0,
                "explicit_witness": nc2b_witness,
            },
        },
        "NC3_L1_unrestricted_counterexample_and_rule110_guard": {
            "triggered": True,
            "NC3a_L1_unrestricted_r1_every_T2_5_counterexample": {
                "triggered": True,
                "algebraic_law": (
                    "Without an L > 1 frozen-epoch IntraEpochAdaptive promise, making r_block = 1 "
                    "reversal every b_0 = T^{2/5} steps (with net advance -> w_B = Theta(B)) yields "
                    "R_total = T / b_0 = T^{3/5} >> T^{1/2}. Enlarging superblock size B multiplies "
                    "r_B by B / b_0 while dividing T / B by B / b_0, keeping (T / B) * r_B = R_total "
                    "= T^{3/5} strictly invariant and forcing S_real = Omega(T^{3/5} * (log T)^2) >> W "
                    "for EVERY B in [1, T]."
                ),
                "by_log2_T": nc3a_rows,
            },
            "NC3b_rule110_w_t_sqrtB_invariance_guard": {
                "triggered": True,
                "algebraic_law": (
                    "For Rule-110 on w = t = sqrt(B), (T / B) * sqrt(B) = T / sqrt(B) >= sqrt(T) "
                    "for EVERY B in [1, T]; and on one fixed w_ca = t_ca = sqrt(T) Rule-110 2-tape TM "
                    f"(w_span = 2*sqrt(T) across both tapes), S_real(T, B) >= {nc3b_rows[0]['fixed_rule110_min_ratio_vs_williams']}x W "
                    f"at T = 2^40 growing to {nc3b_rows[-1]['fixed_rule110_min_ratio_vs_williams']}x W at T = 2^64 "
                    "for EVERY simulator superblock size B in [1, T]."
                ),
                "by_log2_T": nc3b_rows,
            },
        },
    }


# ============================================================================
# 9. Exp 25C: Honest Dual-Regime A / B Scaling Tables (T = 2^40 .. 2^64) +
#             Axis 13 Carving + Candidate 3 Formal Triple-Point Kill Record
# ============================================================================

def _find_regime_a_crossover_log2_T(
    space_fn: Callable[[int], int],
    lo_lt: int = 40,
    hi_lt: int = 160,
) -> Optional[int]:
    """Return smallest even/integer log2_T in [lo_lt, hi_lt] where space_fn(lt) < sqrt(2^lt * lt)."""
    for lt in range(lo_lt, hi_lt + 1):
        W = math.sqrt((1 << lt) * lt)
        if space_fn(lt) < W:
            return lt
    return None


def optimize_regime_b_conservative(log2_T: int, d_fn: Callable[[int], int]) -> Dict[str, object]:
    """Regime B Conservative N37-parity accounting (clean + 7 dirty bits, S_seed = 0):
      w_v = min(b, d_eff(b)) + 2 * log2(T)
      S_cons = max(b, L * w_v) + E * (ceil(L / q) + q * w_v + 2) + 7
    Asymptotic law: DSPACE(O~(T^{2 / (5 - 2*gamma)})) < T^{1/2} for 0 <= gamma < 1/2
    (hits exact Williams wall at gamma = 1/2!).
    """
    T = 1 << log2_T
    W = math.sqrt(T * log2_T)
    best: Optional[Dict[str, object]] = None
    lo = 64
    hi = int(min(T // 4, max(200_000_000, int(W * 40))))

    for i in range(401):
        b = max(64, int(round(lo * ((hi / lo) ** (i / 400.0)))))
        if b > T:
            continue
        R_vis = math.ceil(2.0 * T / b)
        d_raw = d_fn(b)
        fell_back = (d_raw >= b)
        w_eff = b if fell_back else d_raw
        w_v = w_eff + 2 * log2_T
        L_bal = max(1, int(round(b / w_v)))
        cand_Ls = {
            max(1, int(round(((2.0 * R_vis * w_v) ** (2.0 / 3.0)) / w_v))),
            max(1, int(round(math.sqrt(R_vis)))),
            L_bal,
            max(1, L_bal - 1),
            L_bal + 1,
            1,
        }
        for L in cand_Ls:
            q0 = max(1, min(L, int(round(math.sqrt(L / w_v)))))
            for q in (max(1, q0 - 1), q0, min(L, q0 + 1)):
                E_ep = math.ceil(R_vis / L)
                tot = max(b, L * w_v) + E_ep * (math.ceil(L / q) + q * w_v + 2) + 7
                if best is None or tot < int(best["total_dspace_bits"]):
                    best = {
                        "b": b,
                        "L": L,
                        "q": q,
                        "E": E_ep,
                        "d_eff_at_b": d_raw,
                        "w_v_bits": w_v,
                        "fell_back_to_b": fell_back,
                        "total_dspace_bits": tot,
                        "ratio_vs_williams": round(tot / W, 4),
                        "beats_williams_concrete": (tot < W),
                    }
    assert best is not None
    return best


def optimize_regime_b_additive(log2_T: int, d_fn: Callable[[int], int]) -> Dict[str, object]:
    """Regime B Exact Additive S_5 Leaf-Stack accounting (clean + 7 dirty bits, S_seed = 0):
      S_add = max(b, L) + E * (2 * ceil(L / q) + 2 * q + 2 * d_eff(b) + 2 * log2(T)) + 7
    Asymptotic law:
      - DSPACE(O~(T^{2/5})) for ALL 0 <= gamma <= 1/2 (including Rule-110 gamma = 1/2!),
      - DSPACE(O~(T^{1 / (3 - gamma)})) < T^{1/2} for 1/2 <= gamma < 1,
      - Hits exact Williams wall ONLY at linear depth gamma = 1 (min(r_block, w_span) = Theta(b))!
    """
    T = 1 << log2_T
    W = math.sqrt(T * log2_T)
    best: Optional[Dict[str, object]] = None
    lo = 64
    hi = int(min(T // 4, max(200_000_000, int(W * 40))))

    for i in range(401):
        b = max(64, int(round(lo * ((hi / lo) ** (i / 400.0)))))
        if b > T:
            continue
        R_vis = math.ceil(2.0 * T / b)
        d_raw = d_fn(b)
        cand_Ls = {
            b,
            max(1, b - 1),
            b + 1,
            max(1, b // 2),
            b * 2,
            max(1, int(round(math.sqrt(R_vis)))),
            max(1, int(round(math.sqrt(2.0 * T * max(1, d_raw) / b)))),
            1,
        }
        for L in cand_Ls:
            q0 = max(1, min(L, int(round(math.sqrt(L)))))
            for q in (max(1, q0 - 1), q0, min(L, q0 + 1)):
                E_ep = math.ceil(R_vis / L)
                frame = 2 * math.ceil(L / q) + 2 * q + 2 * d_raw + 2 * log2_T
                tot = max(b, L) + E_ep * frame + 7
                if best is None or tot < int(best["total_dspace_bits"]):
                    best = {
                        "b": b,
                        "L": L,
                        "q": q,
                        "E": E_ep,
                        "d_eff_at_b": d_raw,
                        "frame_bits": frame,
                        "total_dspace_bits": tot,
                        "ratio_vs_williams": round(tot / W, 4),
                        "beats_williams_concrete": (tot < W),
                    }
    assert best is not None
    return best


def run_exp25c() -> Dict[str, object]:
    """Run Exp 25C: Dual-Regime A/B scaling tables, Axis 13 carving, and Candidate 3 kill."""
    t0 = time.perf_counter()
    T40 = 1 << 40
    assert round(math.sqrt(T40 * 40), 1) == 6_631_776.9

    # ------------------------------------------------------------------
    # Regime A Table: Unrestricted Real Arbitrary-delta 2-Tape TM (L = 1)
    # ------------------------------------------------------------------
    regime_a_by_T: List[Dict[str, object]] = []
    for log2_T in (40, 48, 56, 64):
        T = 1 << log2_T
        W = math.sqrt(T * log2_T)

        # Part A1: Global reversal budgets R_total = T^alpha (100% oblivious B = T, ZERO spacing promise!)
        rev_rows: Dict[str, Dict[str, object]] = {}
        for key, alpha_str, alpha in (
            ("alpha_0_R1", "0 (R = 1)", 0.0),
            ("alpha_1_4", "1/4", 0.25),
            ("alpha_1_3", "1/3", 1.0 / 3.0),
            ("alpha_1_2_WALL", "1/2 (WALL)", 0.5),
        ):
            R_tot = 1 if alpha == 0.0 else math.ceil(T ** alpha)
            s_s5, d1, _d2, _de = _regime_a_superblock_space(log2_T, T, R_tot, T)
            # Tight Savitch-direct STCON on 1DFA(2) removes the 2x Barrington factor:
            s_savitch_direct = d1 + 2 * log2_T + 7
            rev_rows[key] = {
                "alpha": alpha_str,
                "R_total": R_tot,
                "B_oblivious": T,
                "d1_exact": d1,
                "S_s5_chaining_bits": s_s5,
                "ratio_s5_vs_williams": round(s_s5 / W, 4),
                "beats_williams_s5": (s_s5 < W),
                "S_savitch_direct_bits": s_savitch_direct,
                "ratio_savitch_vs_williams": round(s_savitch_direct / W, 4),
                "beats_williams_savitch": (s_savitch_direct < W),
            }

        # Part A2: Superblock active-span rates (T / B) * w_B = T^beta (worst-case r_B = B reversals!)
        span_rows: Dict[str, Dict[str, object]] = {}
        for key, desc, m_exp, w_exp in (
            ("wT_T_1_4", "Global active span w_T = T^{1/4} (B = T, r = Theta(T))", 0.0, 0.25),
            ("rate_T_1_3", "Superblock span rate (T/B)*w_B = T^{1/3} (M=T^{1/6}, w_B=T^{1/6}, r_B=B)", 1.0 / 6.0, 1.0 / 6.0),
            ("rate_T_3_8", "Superblock span rate (T/B)*w_B = T^{3/8} (M=T^{1/4}, w_B=T^{1/8}, r_B=B)", 0.25, 0.125),
            ("rule110_WALL", "Rule-110 converse w = t = sqrt(T) (r_T = w_T = 2*sqrt(T), WALL)", 0.0, 0.5),
        ):
            M_blk = 1 if m_exp == 0.0 else math.ceil(T ** m_exp)
            B_sz = max(2, math.ceil(T / M_blk))
            w_B = (2 * (1 << (log2_T // 2))) if key == "rule110_WALL" else math.ceil(T ** w_exp)
            r_B = w_B if key == "rule110_WALL" else B_sz
            s_s5, _d1, d2, d_eff = _regime_a_superblock_space(log2_T, B_sz, r_B, w_B)
            span_rows[key] = {
                "description": desc,
                "M_superblocks": math.ceil(T / B_sz),
                "B_superblock_len": B_sz,
                "w_B_active_span": w_B,
                "r_B_reversals": r_B,
                "d2_savitch_exact": d2,
                "d_eff": d_eff,
                "S_s5_chaining_bits": s_s5,
                "ratio_s5_vs_williams": round(s_s5 / W, 4),
                "beats_williams_s5": (s_s5 < W),
            }

        # Sanity assertions matching honest dual-regime theorem
        assert bool(rev_rows["alpha_0_R1"]["beats_williams_s5"])
        assert bool(rev_rows["alpha_1_4"]["beats_williams_savitch"])
        assert not bool(rev_rows["alpha_1_2_WALL"]["beats_williams_s5"])
        assert not bool(rev_rows["alpha_1_2_WALL"]["beats_williams_savitch"])
        assert bool(span_rows["wT_T_1_4"]["beats_williams_s5"])
        assert bool(span_rows["rate_T_1_3"]["beats_williams_s5"])
        assert bool(span_rows["rate_T_3_8"]["beats_williams_s5"])
        assert not bool(span_rows["rule110_WALL"]["beats_williams_s5"])
        if log2_T >= 48:
            assert bool(rev_rows["alpha_1_4"]["beats_williams_s5"])
        if log2_T >= 64:
            assert bool(rev_rows["alpha_1_3"]["beats_williams_savitch"])

        regime_a_by_T.append({
            "log2_T": log2_T,
            "T": T,
            "williams_sqrt_TlogT_bits": round(W, 1),
            "global_reversal_regimes": rev_rows,
            "superblock_active_span_regimes": span_rows,
        })

    # Exact Williams crossover log2_T for Regime A alpha = 1/4 and 1/3
    cx_a14_s5 = _find_regime_a_crossover_log2_T(
        lambda lt: _regime_a_superblock_space(lt, 1 << lt, math.ceil((1 << lt) ** 0.25), 1 << lt)[0]
    )
    cx_a13_s5 = _find_regime_a_crossover_log2_T(
        lambda lt: _regime_a_superblock_space(lt, 1 << lt, math.ceil((1 << lt) ** (1.0 / 3.0)), 1 << lt)[0]
    )
    cx_a13_sav = _find_regime_a_crossover_log2_T(
        lambda lt: _regime_a_superblock_space(lt, 1 << lt, math.ceil((1 << lt) ** (1.0 / 3.0)), 1 << lt)[1] + 2 * lt + 7
    )
    assert cx_a14_s5 is not None and cx_a14_s5 <= 42
    assert cx_a13_sav is not None and cx_a13_sav <= 64
    assert cx_a13_s5 is not None and cx_a13_s5 <= 72

    # ------------------------------------------------------------------
    # Regime B Table: Wall-2 E-Epoch IntraEpochAdaptive TM with Real 2-Tape
    #                 b-step Sub-Block F_v (BOTH Conservative & Additive!)
    # ------------------------------------------------------------------
    def _d_eff_2tape(r_val: int, w_val: int, b: int) -> int:
        lb = max(1, math.ceil(math.log2(max(2, b))))
        return min((r_val + 1) * lb * lb, w_val * lb)

    regime_b_specs: List[Tuple[str, str, str, str, str, Callable[[int], int]]] = [
        (
            "r0_1dfa2",
            "r_block = 0 (monotonic 1DFA(2), d_eff = (log2 b)^2)",
            "0",
            "2/5 (0.4000)",
            "2/5 (0.4000)",
            lambda b: _d_eff_2tape(0, b, b),
        ),
        (
            "w_b1_4_savitch",
            "w_span = b^{1/4} (Savitch narrow-span, r = Theta(b), d_eff = b^{1/4} log2 b)",
            "1/4",
            "4/9 (0.4444)",
            "2/5 (0.4000)",
            lambda b: _d_eff_2tape(b, max(1, math.ceil(b ** 0.25)), b),
        ),
        (
            "r_b1_4_1dfa2",
            "r_block = b^{1/4} (1DFA(2), w = b, d_eff = (b^{1/4}+1) (log2 b)^2)",
            "1/4",
            "4/9 (0.4444)",
            "2/5 (0.4000)",
            lambda b: _d_eff_2tape(max(1, math.ceil(b ** 0.25)), b, b),
        ),
        (
            "w_b1_3_savitch",
            "w_span = b^{1/3} (Savitch narrow-span, r = Theta(b), d_eff = b^{1/3} log2 b)",
            "1/3",
            "6/13 (0.4615)",
            "2/5 (0.4000)",
            lambda b: _d_eff_2tape(b, max(1, math.ceil(b ** (1.0 / 3.0))), b),
        ),
        (
            "rule110_gamma_1_2",
            "Rule-110 witness r_block = w_span = b^{1/2} (d_eff = b^{1/2} log2 b: CONS WALL, ADD BREACH!)",
            "1/2",
            "1/2 (0.5000 CONS WALL)",
            "2/5 (0.4000 ADD BREACH!)",
            lambda b: _d_eff_2tape(max(1, math.ceil(b ** 0.5)), max(1, math.ceil(b ** 0.5)), b),
        ),
        (
            "w_b2_3_savitch",
            "min(r_block, w_span) = b^{2/3} (d_eff = b^{2/3} log2 b: CONS WALL, ADD 3/7 BREACH!)",
            "2/3",
            "1/2 (CONS WALL)",
            "3/7 (0.4286 ADD BREACH!)",
            lambda b: _d_eff_2tape(b, max(1, math.ceil(b ** (2.0 / 3.0))), b),
        ),
        (
            "w_b3_4_savitch",
            "min(r_block, w_span) = b^{3/4} (d_eff = b^{3/4} log2 b: CONS WALL, ADD 4/9 BREACH!)",
            "3/4",
            "1/2 (CONS WALL)",
            "4/9 (0.4444 ADD BREACH!)",
            lambda b: _d_eff_2tape(b, max(1, math.ceil(b ** 0.75)), b),
        ),
        (
            "linear_gamma_1_WALL",
            "Full sequential min(r_block, w_span) = b (d_eff = b log2 b: BOTH CONS & ADD WALL!)",
            "1",
            "1/2 (0.5000 WALL)",
            "1/2 (0.5000 WALL)",
            lambda b: _d_eff_2tape(b, b, b),
        ),
    ]

    regime_b_by_T: List[Dict[str, object]] = []
    for log2_T in (40, 48, 56, 64):
        T = 1 << log2_T
        W = math.sqrt(T * log2_T)
        rows_map: Dict[str, Dict[str, object]] = {}
        for key, desc, gamma_s, exp_c, exp_a, d_fn in regime_b_specs:
            opt_c = optimize_regime_b_conservative(log2_T, d_fn)
            opt_a = optimize_regime_b_additive(log2_T, d_fn)
            rows_map[key] = {
                "description": desc,
                "gamma": gamma_s,
                "asymptotic_exp_conservative": exp_c,
                "asymptotic_exp_additive": exp_a,
                "conservative_q_times_wv": opt_c,
                "additive_q_plus_d": opt_a,
            }
        # Verify sharp dual-accounting dichotomy on Rule-110 (gamma = 1/2) & linear (gamma = 1)
        assert bool(rows_map["r0_1dfa2"]["conservative_q_times_wv"]["beats_williams_concrete"])  # type: ignore[index]
        assert bool(rows_map["w_b1_4_savitch"]["conservative_q_times_wv"]["beats_williams_concrete"])  # type: ignore[index]
        assert bool(rows_map["w_b1_3_savitch"]["conservative_q_times_wv"]["beats_williams_concrete"])  # type: ignore[index]
        assert not bool(rows_map["rule110_gamma_1_2"]["conservative_q_times_wv"]["beats_williams_concrete"])  # type: ignore[index]
        assert bool(rows_map["rule110_gamma_1_2"]["additive_q_plus_d"]["beats_williams_concrete"])  # type: ignore[index]
        assert bool(rows_map["w_b2_3_savitch"]["additive_q_plus_d"]["beats_williams_concrete"])  # type: ignore[index]
        assert bool(rows_map["w_b3_4_savitch"]["additive_q_plus_d"]["beats_williams_concrete"])  # type: ignore[index]
        assert not bool(rows_map["linear_gamma_1_WALL"]["conservative_q_times_wv"]["beats_williams_concrete"])  # type: ignore[index]
        assert not bool(rows_map["linear_gamma_1_WALL"]["additive_q_plus_d"]["beats_williams_concrete"])  # type: ignore[index]

        regime_b_by_T.append({
            "log2_T": log2_T,
            "T": T,
            "williams_sqrt_TlogT_bits": round(W, 1),
            "subblock_families": rows_map,
        })

    # Also verify exact additive raw linear circuit depth d = b hits exponent 1/2:
    # S_add(d = b) >= b + (2T / b^2) * 2b = b + 4T / b >= 4 * sqrt(T) = Theta(T^{1/2}).
    raw_linear_d_wall: List[Dict[str, object]] = []
    for log2_T in (40, 48, 56, 64):
        T = 1 << log2_T
        opt_raw_b = optimize_regime_b_additive(log2_T, lambda b: b)
        lb_4sqrtT = 4.0 * math.sqrt(T)
        assert int(opt_raw_b["total_dspace_bits"]) >= lb_4sqrtT
        raw_linear_d_wall.append({
            "log2_T": log2_T,
            "opt_bits_raw_d_eq_b": opt_raw_b["total_dspace_bits"],
            "exact_lower_bound_4_sqrt_T": round(lb_4sqrtT, 1),
            "ratio_over_sqrt_T": round(int(opt_raw_b["total_dspace_bits"]) / math.sqrt(T), 4),
            "asymptotic_space_exponent": "1/2 (0.5000 -- ZERO T^{1/2 - eps} gain!)",
        })

    # ------------------------------------------------------------------
    # Axis 13 Carving Summary
    # ------------------------------------------------------------------
    axis13_carving = {
        "axis_number": 13,
        "axis_name": "Axis 13: Physical 2-Tape Reversal/Active-Span Budget & P-Complete Sequential Circuit Depth",
        "block_depth_theorem": "d_eff(b) <= O(min((r_block + 1) * (log b)^2, w_span * log b))",
        "regime_A_unrestricted_L1": {
            "space_bound": "DSPACE(O~((T / B) * min((r_B + 1) * (log B)^2, w_B * log B))) (clean + 7 bits, S_seed = 0)",
            "breach_condition": "Global reversals R_total = O~(T^{1/2 - eps}) OR superblock active-span rate (T / B) * w_B = O~(T^{1/2 - eps})",
            "wall_condition": "R_total = Omega(T^{1/2}) AND (T / B) * w_B = Omega(T^{1/2}) for all B (witnessed by Rule-110 w = t = sqrt(T))",
        },
        "regime_B_E_epoch_IntraEpochAdaptive": {
            "conservative_accounting_q_times_wv": {
                "space_bound": "DSPACE(O~(T^{2 / (5 - 2*gamma)})) < T^{1/2} for 0 <= gamma < 1/2",
                "axis13_wall": "min(r_block, w_span) = Omega(sqrt(b)) AND P-complete sequential depth d = Omega(sqrt(b)) (Rule-110 witness!)",
            },
            "additive_accounting_q_plus_d": {
                "space_bound": "DSPACE(O~(T^{2/5})) for 0 <= gamma <= 1/2; DSPACE(O~(T^{1 / (3 - gamma)})) < T^{1/2} for 1/2 <= gamma < 1",
                "axis13_wall": "min(r_block, w_span) = Omega(b) AND P-complete sequential depth d = Omega(b) (gamma = 1 linear-depth CVP_b wall!)",
            },
        },
        "post_probe24_fortress_impact": (
            "Probe 24's non-abelian S_5/A_5 7-bit catalytic engine shatters BOTH remaining "
            "12-Axis Fortress survivors (bit-by-bit interleaved MOD_6(<x, y>) and central MAJ_b(<x, y>)) "
            "as well as ALL NC^1, NL, NC^2, and sublinear-depth d = b^gamma circuits. Probe 25 proves "
            "that ANY surviving real 2-tape TM block must simultaneously violate BOTH few-reversals "
            "(1DFA(2)) AND narrow-active-span (Savitch), forcing min(r_block, w_span) = Omega(sqrt(b)) "
            "[conservative] / Omega(b) [additive] AND genuine P-complete sequential circuit depth d!"
        ),
    }

    # ------------------------------------------------------------------
    # Candidate 3 Formal Triple-Point Kill Record (0 builder budget)
    # ------------------------------------------------------------------
    barrington_pbp_witness = [
        {"depth_d": d, "pbp_length_4_pow_d_log2": 2 * d, "clean_stack_bits_lb": 2 * d}
        for d in (4, 8, 16, 32, 64)
    ]
    t40_lin_add = regime_b_by_T[0]["subblock_families"]["linear_gamma_1_WALL"]["additive_q_plus_d"]  # type: ignore[index]
    t64_lin_add = regime_b_by_T[-1]["subblock_families"]["linear_gamma_1_WALL"]["additive_q_plus_d"]  # type: ignore[index]
    t40_r110_a = regime_a_by_T[0]["superblock_active_span_regimes"]["rule110_WALL"]  # type: ignore[index]
    t64_r110_a = regime_a_by_T[-1]["superblock_active_span_regimes"]["rule110_WALL"]  # type: ignore[index]

    candidate3_formal_kill_record = {
        "candidate": "Candidate 3: Can S_5 / GL_n / BCKLS Catalysis Break P-Complete CVP_b or Rule-110 Depth-Omega(sqrt(b))/Omega(b) Blocks?",
        "verdict": "CONFIRMED KILL (0 builder budget; 3 independent complexity-theoretic & algebraic walls)",
        "point_1_width_O1_pbp_vs_P_eq_NC": {
            "obstruction": (
                "By Barrington's theorem, width-O(1) permutation branching programs (e.g., width-5 S_5) "
                "of length L_PBP correspond to circuits of depth d = Theta(log L_PBP), requiring clean "
                "instruction-pointer stack w_v = Omega(d) bits. Compressing a depth-d P-complete block "
                "(CVP_b or Rule-110) to w_v = O(polylog b) would prove P subset NC, and compressing "
                "d = Omega(sqrt(b)) general P-complete blocks to w_v = o(sqrt(b)) would yield "
                "P subset DSPACE(n^{1/2 - eps}), violating standard P-completeness / circuit-depth barriers."
            ),
            "concrete_barrington_stack_witness": barrington_pbp_witness,
        },
        "point_2_bckls_cspace_log_n_is_TC1_not_P_complete_CVP": {
            "obstruction": (
                "Buhrman-Cleve-Koucky-Loff-Speelman (BCKLS, STOC 2014) prove TC^1 subset CSPACE(log n) "
                "(depth O((log b)^2) uniform threshold circuits via transparent register straight-line "
                "programs), and Cook-Mertz (2024) TreeEval gives DSPACE(log n * log log n) for trees, "
                "NOT general DAG P-complete Circuit Value Problem CVP_b. Whether P subset CSPACE(log n) "
                "(or even P subset CSPACE(n^{1/2 - eps})) remains completely open; BCKLS / GL_n ring "
                "catalysis cannot collapse P-complete sequential depth d = Omega(sqrt(b)) or Omega(b)."
            ),
            "known_inclusion_boundary": "NC^1 subset L subset NL subset TC^1 subset CSPACE(log n) <=? P (CVP_b, Rule-110)",
        },
        "point_3_exact_additive_gamma1_and_unrestricted_rule110_walls": {
            "obstruction": (
                "Even with zero-overhead additive q + d leaf-stack in E-epoch IntraEpochAdaptive "
                "(Regime B), linear depth d = Theta(b) (gamma = 1) hits exact exponent 1/(3-1) = 1/2 "
                "(raw d = b gives S >= 4*sqrt(T); real 2-tape Savitch d_eff = b*log2(b) gives "
                f"{t40_lin_add['ratio_vs_williams']}x W at T = 2^40 and {t64_lin_add['ratio_vs_williams']}x W "
                "at T = 2^64, converging strictly above exact asymptotic lower bound 2.0000x W). "
                "Simultaneously, on unrestricted L = 1 2-tape TMs (Regime A), Rule-110 with "
                "w = t = sqrt(B) hits (T / B) * sqrt(B) = T / sqrt(B) >= sqrt(T) for EVERY B in [1, T] "
                f"({t40_r110_a['ratio_s5_vs_williams']}x W at T = 2^40 growing to "
                f"{t64_r110_a['ratio_s5_vs_williams']}x W at T = 2^64)."
            ),
            "regime_B_additive_gamma1_real_2tape_T40_ratio": t40_lin_add["ratio_vs_williams"],
            "regime_B_additive_gamma1_real_2tape_T64_ratio": t64_lin_add["ratio_vs_williams"],
            "regime_B_additive_raw_d_eq_b_wall": raw_linear_d_wall,
            "regime_A_rule110_T40_ratio": t40_r110_a["ratio_s5_vs_williams"],
            "regime_A_rule110_T64_ratio": t64_r110_a["ratio_s5_vs_williams"],
        },
    }

    return {
        "status": "PASS",
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "williams_benchmark_formula": "W(T) = sqrt(T * log2(T)) (6,631,776.9 bits at T = 2^40)",
        "honest_time_complexity_disclosure": (
            "Nested superblock / E-epoch S_5 Barrington execution runs in exponential time "
            "M^E = 2^{O(E * d)} <= 2^S (100% valid for deterministic DSPACE(S), NOT poly(T) time)."
        ),
        "regime_A_unrestricted_L1_2tape_tm": {
            "model": (
                "Unrestricted real arbitrary-delta 2-tape TM (L = 1, ZERO frozen-epoch promise): "
                "S_real(T, B) = ceil(T / B) * (2 * d_eff(B) + 2 * log2(T)) + 7, where "
                "d_eff(B) = min((r_B + 1)*ceil(log2 B)*(2*ceil(log2 B) + 4), "
                "ceil(log2 B)*(w_B + 2*ceil(log2 w_B) + 4))."
            ),
            "crossover_log2_T": {
                "alpha_1_4_s5_chaining": cx_a14_s5,
                "alpha_1_3_savitch_direct": cx_a13_sav,
                "alpha_1_3_s5_chaining": cx_a13_s5,
            },
            "scaling_table_T40_to_T64": regime_a_by_T,
        },
        "regime_B_E_epoch_IntraEpochAdaptive_real_2tape_subblock": {
            "conservative_model": "S_cons = max(b, L*w_v) + E*(ceil(L/q) + q*w_v + 2) + 7, w_v = min(b, d_eff(b)) + 2*log2(T)",
            "additive_model": "S_add = max(b, L) + E*(2*ceil(L/q) + 2*q + 2*d_eff(b) + 2*log2(T)) + 7",
            "d_eff_formula": "d_eff(b) = min((r_block + 1) * (ceil(log2 b))^2, w_span * ceil(log2 b))",
            "scaling_table_T40_to_T64": regime_b_by_T,
        },
        "axis13_carving": axis13_carving,
        "candidate3_formal_triple_point_kill_record": candidate3_formal_kill_record,
    }


# ============================================================================
# 10. Hygiene Gate & Main Entrypoint
# ============================================================================

def check_hygiene(json_path: Path) -> Dict[str, object]:
    """Verify AST stdlib-only imports, pure 7-bit ASCII, zero em/en dashes, header & frame_lint == 0."""
    non_ascii: List[str] = []
    bad_dashes: List[str] = []
    for p in (SCRIPT_PATH, json_path):
        if p.exists():
            raw = p.read_bytes()
            if any(byte >= 128 for byte in raw):
                non_ascii.append(p.name)
            if b"\xe2\x80\x94" in raw or b"\xe2\x80\x93" in raw:
                bad_dashes.append(p.name)

    py_text = SCRIPT_PATH.read_text(encoding="ascii")
    header_ok = (
        "FRAME: exploration" in py_text
        and "CARRIER: catalytic_tape" in py_text
        and "CONSTRUCTION INPUTS:" in py_text
        and "VERIFICATION INPUTS:" in py_text
    )

    tree = ast.parse(py_text, filename=SCRIPT_PATH.name)
    imported_tops: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_tops.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_tops.add(node.module.split(".")[0])
    stdlib_names = set(sys.stdlib_module_names)
    non_stdlib = sorted(m for m in imported_tops if m not in stdlib_names)

    rc = -1
    lint_out = ""
    if FRAME_LINT.exists():
        proc = subprocess.run(
            [sys.executable, str(FRAME_LINT)],
            capture_output=True,
            text=True,
            check=False,
        )
        rc = proc.returncode
        lint_out = (proc.stdout + proc.stderr).strip()

    assert len(non_ascii) == 0, f"Non-ASCII bytes detected in: {non_ascii}"
    assert len(bad_dashes) == 0, f"Em/en-dash detected in: {bad_dashes}"
    assert header_ok, "Missing required FRAME/CARRIER/CONSTRUCTION/VERIFICATION docstring headers"
    assert len(non_stdlib) == 0, f"Non-stdlib imports detected: {non_stdlib}"
    assert rc == 0, f"frame_lint.py failed with rc={rc}: {lint_out}"

    return {
        "ast_stdlib_only_verified": True,
        "imported_stdlib_modules": sorted(imported_tops),
        "pure_ascii_ok": True,
        "zero_em_en_dash_ok": True,
        "docstring_headers_ok": header_ok,
        "frame_lint_rc": rc,
        "frame_lint_output": lint_out,
        "runtime_dag_memoization_used": False,
    }


def main() -> int:
    t0 = time.perf_counter()
    exp25a = run_exp25a()
    exp25b = run_exp25b()
    exp25c = run_exp25c()
    t_compute = time.perf_counter()

    out_path = ROOT / "probe25_results.json"
    payload: Dict[str, object] = {
        "probe": (
            "Stage N40 Exploration Probe 25: Physical 2-Tape TM Block-Depth Theorem "
            "(d_eff(b) <= O(min((r_block + 1)*(log b)^2, w_span * log b))), Honest Dual-Regime "
            "A/B Space Bounds, Live Real 2-Tape TM Compilers + Zero-Memo S_5 Block + Rule-110 "
            "Witness, Axis 13 Carving, and Candidate 3 Formal Triple-Point Kill Record"
        ),
        "stage": "N40",
        "overall_status": "PASS",
        "runtime_seconds": round(t_compute - t0, 4),
        "frame": "exploration",
        "carrier": "catalytic_tape",
        "ast_stdlib_only_verified": True,
        "exp25a": exp25a,
        "exp25b": exp25b,
        "exp25c": exp25c,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="ascii")

    hygiene = check_hygiene(out_path)
    t_end = time.perf_counter()
    payload["runtime_seconds"] = round(t_end - t0, 4)
    payload["ast_stdlib_only_verified"] = bool(hygiene["ast_stdlib_only_verified"])
    payload["hygiene"] = hygiene
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="ascii")

    # Final byte check on written JSON
    raw_json = out_path.read_bytes()
    assert not any(byte >= 128 for byte in raw_json), "Non-ASCII byte in probe25_results.json!"
    assert b"\xe2\x80\x94" not in raw_json and b"\xe2\x80\x93" not in raw_json

    # Print concise verified summary
    s5_live = exp25a["live_zero_memo_s5_compiled_block_eval"]
    r110_w = exp25a["live_rule110_converse_witness"]["widths_verified"]
    t40_a = exp25c["regime_A_unrestricted_L1_2tape_tm"]["scaling_table_T40_to_T64"][0]
    t64_a = exp25c["regime_A_unrestricted_L1_2tape_tm"]["scaling_table_T40_to_T64"][-1]
    t40_b = exp25c["regime_B_E_epoch_IntraEpochAdaptive_real_2tape_subblock"]["scaling_table_T40_to_T64"][0]["subblock_families"]
    t64_b = exp25c["regime_B_E_epoch_IntraEpochAdaptive_real_2tape_subblock"]["scaling_table_T40_to_T64"][-1]["subblock_families"]

    print(
        f"[Probe 25] PASS in {payload['runtime_seconds']:.4f}s "
        f"(25A={exp25a['elapsed_sec']}s, 25B={exp25b['elapsed_sec']}s, 25C={exp25c['elapsed_sec']}s)"
    )
    print(
        f"  Exp 25A: Compiler1 1DFA(2) 100% exact (b=4: 256/256, mono b=8/12: 128+64, rev r=0,1,2 b=8/10: 128+64); "
        f"Live S_5 compiled block: 256/256 xy exact+restored, 120/120 tau_0 (f=1 & f=0), "
        f"AND-depth={s5_live['and_commutator_depth']}, peak_clean_stack={s5_live['peak_clean_stack_bits']}b + 7b dirty; "
        f"Compiler2 Savitch 100% exact (w=3,4 x b=32,64); "
        f"Rule-110 2-tape TM 100% exact w=4..32 (w=32: b={r110_w[-1]['exact_tm_steps_b']}, "
        f"r={r110_w[-1]['exact_r_block']}, w_span={r110_w[-1]['exact_w_span']})"
    )
    print(
        f"  Exp 25B (3/3 NCs): NC1 naive_sync_fail_b8={exp25b['NC1_data_dependent_pause_breaks_naive_sync_prefix']['by_b'][0]['naive_sync_failure_rate']}, "
        f"NC2a no_sym_corrupt={exp25b['NC2_dropping_sym_state_or_active_cell_corrupts_output']['NC2a_drop_sym1_sym2_from_1dfa2_on_pause_overwrite']['corruption_rate']}, "
        f"NC2b drop_cell_corrupt={exp25b['NC2_dropping_sym_state_or_active_cell_corrupts_output']['NC2b_drop_1_active_cell_from_savitch_w_span']['corruption_rate']}, "
        f"NC3a L=1_min_T40={exp25b['NC3_L1_unrestricted_counterexample_and_rule110_guard']['NC3a_L1_unrestricted_r1_every_T2_5_counterexample']['by_log2_T'][0]['min_ratio_vs_williams_over_all_B']}x W, "
        f"NC3b Rule110_min_T40={exp25b['NC3_L1_unrestricted_counterexample_and_rule110_guard']['NC3b_rule110_w_t_sqrtB_invariance_guard']['by_log2_T'][0]['fixed_rule110_min_ratio_vs_williams']}x W"
    )
    print(
        f"  Exp 25C Regime A (L=1): T40 R=1:{t40_a['global_reversal_regimes']['alpha_0_R1']['ratio_s5_vs_williams']}x, "
        f"R=T^1/4(Sav/S5):{t40_a['global_reversal_regimes']['alpha_1_4']['ratio_savitch_vs_williams']}x/{t40_a['global_reversal_regimes']['alpha_1_4']['ratio_s5_vs_williams']}x, "
        f"span_T^3/8:{t40_a['superblock_active_span_regimes']['rate_T_3_8']['ratio_s5_vs_williams']}x, "
        f"Rule110_WALL:{t40_a['superblock_active_span_regimes']['rule110_WALL']['ratio_s5_vs_williams']}x | "
        f"T64 R=T^1/4:{t64_a['global_reversal_regimes']['alpha_1_4']['ratio_s5_vs_williams']}x, "
        f"R=T^1/3(Sav):{t64_a['global_reversal_regimes']['alpha_1_3']['ratio_savitch_vs_williams']}x"
    )
    print(
        f"  Exp 25C Regime B (E-Epoch): "
        f"T40 CONS[r=0:{t40_b['r0_1dfa2']['conservative_q_times_wv']['ratio_vs_williams']}x, "
        f"w=b^1/4:{t40_b['w_b1_4_savitch']['conservative_q_times_wv']['ratio_vs_williams']}x, "
        f"Rule110_WALL:{t40_b['rule110_gamma_1_2']['conservative_q_times_wv']['ratio_vs_williams']}x] | "
        f"T40 ADD[r=0:{t40_b['r0_1dfa2']['additive_q_plus_d']['ratio_vs_williams']}x, "
        f"Rule110:{t40_b['rule110_gamma_1_2']['additive_q_plus_d']['ratio_vs_williams']}x, "
        f"b^3/4:{t40_b['w_b3_4_savitch']['additive_q_plus_d']['ratio_vs_williams']}x, "
        f"gamma1_WALL:{t40_b['linear_gamma_1_WALL']['additive_q_plus_d']['ratio_vs_williams']}x] | "
        f"T64 ADD[Rule110:{t64_b['rule110_gamma_1_2']['additive_q_plus_d']['ratio_vs_williams']}x, "
        f"gamma1_WALL:{t64_b['linear_gamma_1_WALL']['additive_q_plus_d']['ratio_vs_williams']}x]"
    )
    print(
        f"  Hygiene: stdlib_only={hygiene['ast_stdlib_only_verified']}, ascii={hygiene['pure_ascii_ok']}, "
        f"zero_em_en_dash={hygiene['zero_em_en_dash_ok']}, frame_lint_rc={hygiene['frame_lint_rc']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
