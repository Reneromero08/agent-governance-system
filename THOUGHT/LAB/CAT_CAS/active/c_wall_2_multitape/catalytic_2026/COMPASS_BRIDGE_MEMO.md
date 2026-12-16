# Compass Obstruction-to-Operator Bridge Memo

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: compass_obstruction_to_operator_audit
CORE_TARGET: C-Wall 3 / C-Wall 2 / matching-vector decoder search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: read-only audit memo; no new experiment run

Date: 2026-12-16
Source: dedicated read-only subagent audit, reviewed by DeepSeek. No files were
changed by the subagent; this memo records its findings and limits.

## 1. What the obstruction-to-operator mechanism actually is

No literal string `obstruction-to-operator` exists under `THOUGHT/LAB`; two
documented loops implement the idea:

1. **Dual-proof pipeline** (`learning_from_contradictions/REPORT.md`,
   `cycles.py`, `compass_dual_proof_engine.py`): take an exact oracle failure
   proof pi (for example an F2 Gauss equation-origin bitset), extract a minimal
   UNSAT core pi*, lift it under the symmetry group (`S_{m+1} x GL(m,F2)`),
   canonicalize a motif `(k_slots, dx_rank)`, and emit a motif-avoiding
   generator/operator. First new failure feeds a new exclusion. This produced
   the `Ten.lean` s=10 map.
2. **W/Link_R quotient loop** (`compass_wave38_unified_indistinguishability_engine.py`):
   `classify_obstruction` separates exact group symmetry, non-transitive
   tolerance chains, and many-to-one non-group fibers; `emit_move_a` reports
   forced errors on W/Link_R; `run_loop2_escalator` selects the cheapest
   supplied refiner that strictly splits Link_R classes.

Automated: exact dual-proof extraction/minimisation, motif lift, predicate
scoring/generator compilation, quotient closure/refiner selection, catalytic
tape restore/involution controls.

Human-supplied: objective, update language, calibration, legal settings,
subset optimiser, candidate refiner pool, symmetry group, and verifier.
Loop #2 autonomous Move-B coupling synthesis outside supplied pools remains
OPEN (`NEON-20261216045501`). `S_5` was selected after seeing `S_4/B_4` miss
24 defects (`COMPASS-20261216042218`); 11 wave overlaps chain into 40 merged
sums under Link_R (`COMPASS-20261216042215`).

## 2. Target (a): smaller Z6 matching-vector families / sparser decoders

Speculative test design: finite oracle at `Z_6/Z_12/Z_15`, `s=2..5`, worlds =
MV families or decoder supports; raw failure = colliding pair or vanishing
polynomial core. Lift under symmetry, quotient-loop it, build blind-spot
twins matching pairwise/CRT-marginal/low-weight probes but differing on a
higher-order joint/CRT-gluing probe. Ask whether the learned motif splits
W/Link_R and beats baseline `h` or decoder term count.

Feasibility: finite checks are cheap (N12-A did exhaustive `S_6 x S_6 =
14,400` and all `7^6 = 117,649` F7 polynomials; Kissat h=2 capacities take
seconds); `s>=5` is blocked; asymptotic payoff chance is low.

Refute if: no beat on held-out `s`/modulus; motif kills a known SAT family or
misses a larger test group; a gain uses nonlinear shears, extra clean bits,
`(9,9)` 2-block diagonal calls, CRT product registers, or hidden tables; loop
still needs a supplied motif.

Prior negative: Stage N12-A KILL: 0 nonlinear-shear compressions across `Z_6`,
`Z_4`, `Z_10`, `Z_12`, `Z_15`, `M_2(F_2)`, `F_2[S_3]`; CRT-marginal collapse,
average-preservation obstruction, `Z_6 S={1,3,4}` `t_min=4` / exact DFT
sparsity 4; nonlinear shears collapse simultaneous kernel `125 -> 87..98` and
reset `36 -> 18`; exact small-`s` bounds (`h=2 N_max=6; h=3 reaches 12;
s=4 <= 4`). N12-C nested FM also fails to beat HPR26; N21 says Z6/MV
single-node tricks cannot move `a+c=1`; N23:45 shows HPR scaling does not
breach Wall 2.

## 3. Target (b): m=4, s=10 and the I1..I5 vs I6 gap

Diagnosis: `s=10` is not an open feasibility gap in the peeled five-shift
model. `Ten.lean` gives a machine-checked `s=10` map with `A1=[1,2,4,8]`,
`A2=[16,32,64,128]` = identity blocks on bits 0..3/4..7; it passes I1..I5,
has 0 quad kills, and is exact-SAT. `A10_QUAD30_FLOOR` passes I1..I4, fails
I5, has 6 forbidden kernel words and 6 quad kills/gauge=30; those kills are
sound. Thus `quad=30` is a property of that single witness, not of the
2-identity-block gauge; under I3 that gauge is WLOG for `s>=8`. The
"escape by leaving the 2-block gauge" wording in
`TREE_LEDGER.md`/`WALL3-20261214153100.md` is unsupported or conflates gauge
with a search-generator restriction.

Real gap: I1..I5 are necessary but not sufficient. `A11` passes I1..I5 and
has 0 forbidden kernel words yet exact F2 UNSAT via a 3,202-equation global
dual proof; `s11_pure_i6_all9_zero_s11` passes all 9 local checks yet is
UNSAT; `m=5,s=14` I7 passes 2,047/2,047 local checks yet is UNSAT with a
2,959-equation proof. This is a long-range dual even-cover/gluing obstruction
not visible to short slot-dependence or commuting-derivative kills. The
bounded s=10 Z3 probe only returned `unknown` (9.4 s), not a wall.

Dedicated experiment (not a claim): (i) audit/reconcile s=10 against Ten and
define any operational "2-block ansatz" precisely; (ii) exact C99 GF(2)
solver over I5-free s=10/11 tuples sampled gauge-fixed, count I5-free UNSAT
at s=10 vs s=11; (iii) feed A11/s11_pure_i6/I7 raw dual proofs through
core-minimise -> symmetry-lift -> motif-compile, test soundness on
Ten/B_4*/W_{4,11} and fresh held-out I5-free tuples; (iv) failure criteria:
0 I5-free UNSAT at s=10 implies gap is s=11-specific; motif killing a
verified SAT witness is unsound; motif fitting only training proofs is
overfit; still-supplied motif means autonomy claim fails.

## 4. Recommendation

Run a real experiment on **(b), recast as the I1..I5 -> I6 global-gluing
experiment**, not "escape s=10 / break the 2-block gauge." It has an exact
finite oracle, verified SAT controls (Ten, B_4*, W_{4,11}) and hard UNSAT
anomalies (A11, pure-I6, I7); (a) faces a strong N12-A KILL and
external-baseline/finite-constant ceiling. Give (a) only a small finite
decoder-sparsity audit if at all.

## 5. Limits

Read-only audit; no experiment run by the subagent; exact line anchors are in
the source files listed above (`learning_from_contradictions/REPORT.md`,
`Ten.lean`, `n12_door_a_z6_matching_vectors/FINDINGS_N12_Z6_MV.md`,
`compass_holo_b5_qemu_stack.py`,
`compass_wave36c1_cwall3_nonlinear_t4_strike.py`, `TREE_LEDGER.md`). No new
claim changes a live lane, allowlist, or wall status.
