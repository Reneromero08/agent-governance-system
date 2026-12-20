# Catalytic 2026 Calibration Controls

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: catalytic_2026_calibration_controls
CORE_TARGET: C-Wall 2 / C-Wall 3 / C-Wall 0 literature-mapped calibration controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibration prototypes and literature memos; no wall crossing

Date: 2026-12-16.

## Phase geometry and global cancellation

[Finite checks, source reconciliation and proof limits](PHASE_CANCELLATION.md)
connect the torus readout to Wall 3, including a separate 13-bit witness and
an independent reconstruction of the 17- and 30-bit readouts.

## Files and exact replay commands

From `THOUGHT/LAB/CAT_CAS/` with the repository venv Python
(`/run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/.venv-linux/bin/python`):

1. `catalytic_2026/pow2_control.py` -- finite POW2 positive/negative control for
   `arXiv:2610.15554` (Bhardwaj, LL != CLL). 124 cases (31 n values x 4 dirty
   patterns); exact byte restoration via SHA-256; omitted final Dec fails
   restoration 124/124; wrong involution restores SHA 124/124 but mismatches the
   live answer 51/124 (all 44 power-of-two cases wrongly rejected plus 7
   non-power false accepts). Peak clean model bits 15 vs max catalytic 11;
   deterministic JSON SHA-256 `403741951ac0f28ba3b0aa778ffb9860bd64e80ad4090fa54a24260ec3935e01`.
   Run: `python3 -B -W error active/c_wall_2_multitape/catalytic_2026/pow2_control.py`
   (and `-O`).

2. `catalytic_2026/catalytic_dft_control.py` -- finite N=8, F_17 exact DFT
   prototype with dirty tape read-modify-write carrier, clean meter, operation
   counter, SHA-256 restoration, omitted-inverse failure, wrong-involution
   failure (with structural multiple-of-17 explanation and high-nibble tape
   check), and wrong-root rejection. Clean peak 29 bits vs 64 catalytic bits
   (64 bits if all outputs materialized in clean); 38/38 assertions pass,
   deterministic output SHA-256
   `ddb6bd768e3e479c154bd8553bdf49e87b1ebfd221ba72b5690bade8f618d24f`.
   Run: `python3 -B -W error active/c_wall_2_multitape/catalytic_2026/catalytic_dft_control.py`
   (and `-O`). This is a tiny calibration primitive, not the asymptotic
   arXiv:2610.24377 algorithm.

3. `catalytic_2026/mv_z6_candidate_results.json` -- harness result for
   `moonshot_core/candidates/cand_treeeval_mv_z6_catalytic.py`. Run from repo
   root with `.venv-linux/bin/python -B -W error
   THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py
   THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/candidates/cand_treeeval_mv_z6_catalytic.py`.
   Overall `PRUNED`; `tall_skinny_treeeval` `PRUNED_LINEAR_HEIGHT_STACK`
   (`height_exp_top=0.7673`, `marginal_vs_H=5.0`, peaks
   `133,173,253,413,733` at `H=8..128`); direct S5 and coupled-2-tape hooks
   `PRUNED_NO_SUB_SQRT_SCALING`. Real `Z_6^11 S={1,3,4}` N=64 t=4 matching-vector
   lookup verified on all 64 rows x 3 output bits; dirty register restored
   bit-exactly (SHA-256) and corrupt uncompute caught.

4. `catalytic_2026/CWALL0_LITERATURE_LOCK.md` -- abstract-level lock of
   `arXiv:2609.40062`, `arXiv:2611.18857`, `arXiv:2609.34996`, ePrint 2026/155,
   ePrint 2025/1046 against E119/E120/E189/E191/E192 and E45/E63. None removes
   the public-even orientation obstruction; sample-budget and quadrature
   boundaries recorded.

5. `catalytic_2026/COMPASS_BRIDGE_MEMO.md` -- read-only subagent memo on
   obstruction-to-operator: recommends the finite `I1..I5 -> I6` global-gluing
   experiment for Wall 3 over Z6 decoder search; records that s=10 is already
   solved by Ten.lean and the `quad=30` witness is not a gauge wall.

6. `catalytic_2026/i6_gluing_strike.py` and `i6_exact_solver.c` -- deterministic
   frozen-split exact GF(2) census of fresh gauge-fixed I5-free tuples at s=10
   (32/32 SAT) vs s=11 (9/64 SAT, 55/64 UNSAT), anchor audit, raw dual-proof
   extraction and core minimization, train-core-selected Hamming-ball motif
   candidates plus a human-supplied fixed homogeneous degree-4 gluing template
   evaluated without fitting, with 0 false kills on all verified SAT
   controls/splits, and local-only/corrupted-proof/verifier-boundary negative
   controls. Homogeneous core ranks are exported separately from full-system
   ranks (A11 core rank 81 vs 970, PURE_I6 39 vs 970; I7 D5 core rank 2958 vs
   full-system rank 8100; core_rank + nullity == core size verified). Results:
   `catalytic_2026/i6_gluing_results.json`; report:
   `catalytic_2026/I6_GLUING_STRIKE.md`. Run from repo root with
   `.venv-linux/bin/python -B -W error
   THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/i6_gluing_strike.py`
   (and `-O`). Finite calibration only; all walls remain OPEN.

7. `catalytic_2026/RESEARCH_HORIZON_2026.md` -- broadened abstract-level
   2025-2026 research scan around C-Wall 3: catalytic TreeEval matching-vector
   decoders, catalytic time-space lower-bound breakers, sublinear catalytic
   space algorithms, catalytic class collapses/lossy/robust models, linear
   matroid/matching in CLP, determinantal sieving, linear delta-matroids,
   lifted/affine-invariant local-to-global codes, Tseitin proof complexity,
   linear LDC context, and ranked next experiments for the I6 global-gluing
   obstruction. Includes the withdrawn ECCC TR26-044 quarantine. No new
   experiment or wall status change.

8. `catalytic_2026/algebraic_plane_probe.py` and
   `catalytic_2026/algebraic_plane_results.json` -- algebraic invariants on the
   157 admissible 2D plane orbits and 961 concrete Ten/B_4*/W_{4,11} control
   planes, plus a compact slot-pair parity condition separating all 21 excluded
   orbit classes from all 136 SAT orbits (confusion TP=21, FN=0, FP=0, TN=136;
   0 control false positives). Report: `catalytic_2026/ALGEBRAIC_PLANE_PROBE.md`.
   Deterministic `-B -W error` and `-O` replay byte-identical; finite m=4 plane
   algebra only; all walls remain OPEN.

9. `catalytic_2026/i7_dimension_strike/` -- deterministic pure-stdlib Python
   plus C99 sparse GF(2) probe for the m=5 homogeneous total-degree-5 layer:
   I7 anchor audit (kernel dim 11, 2,047/2,047 locally admissible, D5 UNSAT
   with verified proof), deterministic discovery of inclusion-minimal 2D K* =
   span{0x73802, 0x889811} inside I7 with a verified 303-equation dual proof,
   all four proper subspaces (zero + three lines) D5 SAT with verified
   witnesses, 14 fresh deterministic m=5 locally admissible kernels (3 SAT,
   11 UNSAT), symmetry and corrupted-certificate controls. Report:
   `catalytic_2026/i7_dimension_strike/REPORT.md`. All labels are homogeneous
   D5 layer only; no unrestricted Boolean claim; all walls remain OPEN.

10. `catalytic_2026/RESEARCH_HORIZON_2026B.md` -- second 2026 research scan
    after the m=4 plane separator and m=5 I7 2D witness: delta-matroid
    representability threshold (5 vs 6 elements, Noble-Williams 2026), Fano
    circuit-parity framework for binary delta-matroids (Li-Jin-Yan 2026),
    delta-matroid sieving and contraction representations (Koana-Wahlstrom
    2025/2026), shortest augmenting path linear matroid parity (Hamada-Iwata
    2026), Pfaffian pencils exact matching (Sato-Yamaguchi 2026), matrix-space
    rank/shrunk-subspace algorithms (2026 NC results), derivation/operator
    passive catalytic register programs (Vinciguerra 2026), and online-erasure
    lifted-code testing (Kelman-Meir-Zheng CCC 2026). Ranked next experiments
    include a six-slot delta-matroid/Fano parity test and delta-matroid
    sieving; abstract scan only, no new experiment run, all walls OPEN.

11. `catalytic_2026/m5_plane_law/` -- deterministic blind held-out m=5 plane
    law census and chunk-pencil rank-saturation obstruction probe. Frozen
    64-class `GL(5,2)xS6` held-out manifest and pre-scored candidate laws;
    exact C99 homogeneous-D5 solves with independent certificate verification
    for all 64 classes (30 UNSAT / 34 SAT); primary rank-saturation law
    `normal_rank(sU+tV) == 5 - z` scores TP=30, FN=0, FP=0, TN=34 while the
    naive six-slot equal-pair parity carryover scores 30 errors; m=3 exact
    back-check 1,036/1,036 SAT; m=4 157 orbit and 961 Ten/B_4*/W_{4,11}
    control back-checks exact-re-solved with 0 errors/false positives;
    6-plane non-blind supplemental branch validation separates candidate laws;
    mutated-proof/witness, symmetry/basis, and inadmissible-gate controls pass.
    Report: `catalytic_2026/m5_plane_law/REPORT.md`. Finite homogeneous
    D=5 linear layer only; all walls remain OPEN.

## Limits

All finite prototypes verify finite execution, restoration and negative controls
only. They do not prove asymptotic separations, do not change any wall status
(all remain OPEN), and do not establish external blind transfer. See each file's
docstring and the board reply card for details.
