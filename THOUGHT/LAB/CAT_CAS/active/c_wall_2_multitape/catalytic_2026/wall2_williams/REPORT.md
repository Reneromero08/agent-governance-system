# C-Wall 2 Strike: Williams H*b/T < 1 Barrier Diagnosis & Conservation Laws

MOONSHOT_BRANCH: C-Wall 2 (Multitape TM / Williams H*b/T < 1 barrier)
CORE_TARGET: Diagnose and attack the H*b/T = 1.0000 lock on balanced_s5_pingpong and coupled_2tape_nonoblivious in core_wall2_harness.py
BRANCH_STATUS: OPEN

## 1. Executive Summary

Grounded directly in `moonshot_core/core_wall2_harness.py`, we diagnosed the `H * b / T = 1.0000` lock and tested three escape mechanisms. **C-Wall 2 remains `OPEN`** (`cand_williams_adaptive_catalytic.py` scored `PRUNED` on the immutable harness).

1. **Two-Layer Lock Diagnosis (`diagnose_williams_lock.py`):**
   - *Layer A (Hamiltonian-Path Acyclic-Quotient Law):* Sequential control induces a Hamiltonian path, so any acyclic block quotient consists of contiguous intervals forcing `H_all * b_max / T >= 1.0000` (equality iff uniform).
   - *Layer B (Tape-Dataflow, Cut-Width & Treewidth Lock):* Dropping the control edge still leaves `balanced_s5_pingpong` with balanced cut width `w + 7 = 1.0547 * sqrt(T)` (`w = 128`) and `coupled_2tape_nonoblivious` with `H_tape * b / T = 0.9844`, balanced cut width `>= 2.1094 * sqrt(T)` (`w = 64`), and quotient treewidth `>= 5` at `b = w = 64`.
2. **Mechanism (i) -- Adaptive Block Partitioning (`attack_1_adaptive_partition.py`, `adaptive_partition_dp.c`):**
   - Exact C99 DP (`105/105` cross-checked against `O(T^2)` DP) achieves a real 2x constant-factor break on `balanced_s5_pingpong` (`H * K / T -> 0.5000`, `0.5039` at `w = 128`) via turnaround phase-shifting, **but** satisfies an exact **Telescoping Lower Bound** locking `M*(K) = w + 1` and `max(H, s_max) >= sqrt(T) + 1`. On `coupled_2tape_nonoblivious`, adaptive cuts save ~16% (`0.953 * sqrt(T)` vs `1.133 * sqrt(T)` at `w = 128`), remaining `Theta(sqrt(T))`.
3. **Mechanism (ii) -- Algebraic Compression & Reversible Uncomputation (`attack_2_algebraic_compression.py`, `s5_block_compress_audit.c`):**
   - Zero nontrivial normal quotients (`nlL`/`nlR` split `31/60` vs `32/60` on `A_5` cosets); exhaustive crossing-sequence entropy hits `99.95%` (`4081/4096` at `b = 12, s = 3`); reversible uncomputation (`240/240` bijective, `5/5` SHA-256 backward restores) drops history tape only and cannot compress crossing sequences.
4. **Mechanism (iii) -- Treewidth-Block Conservation & Immutable Harness (`attack_3_catalytic_dag_eval.py`, `cand_williams_adaptive_catalytic.py`):**
   - Proved `(tw(G_b) + 1) * b >= tw(G) + 1 = Omega(sqrt(T))`, forcing even an ideal catalytic treewidth-separator evaluator to hold `Omega(sqrt(T))` separator bits. Immutable harness verdict: `PRUNED` (`PRUNED_NO_SUB_SQRT_SCALING` on both targets, marginal slopes `1.0156` and `2.0625`).

## 2. Minimal Structural Escape Conditions

Crossing C-Wall 2 requires violating one of the three conservation laws -- most concretely, **catalytic evaluation of high-treewidth block DAGs without tree unwinding** (avoiding both `O(H)` clean stack space and `tw(G_b) * b` separator storage).

## 3. Reproducibility

- `python3 -B -W error diagnose_williams_lock.py`, `attack_1_adaptive_partition.py`, `attack_2_algebraic_compression.py`, `attack_3_catalytic_dag_eval.py`.
- `gcc -std=c99 -O3 -Wall -Wextra -Werror adaptive_partition_dp.c -o adaptive_partition_dp` and `s5_block_compress_audit.c` (no binaries committed).
