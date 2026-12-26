# Q36: Bohm Implicate/Explicate Enfolding Below Quantum Code Distance (P-010)

## Hypothesis

In quantum error-correcting stabilizer codes and Haar-random holographic
isometric encoders, logical information is enfolded nonlocally across physical
carriers in an implicate order: any physical subset S strictly smaller than the
code distance d reveals zero information about the encoded logical state
(indistinguishable reduced density matrices and zero quantum mutual information
with a purifying reference qubit R), whereas any complementary explicate subset
S^c of size at least n - (d - 1) permits exact decoding of arbitrary logical
superpositions. On continuous Haar-random isometric encoders, logical mutual
information follows the Page-theorem transition across subsystem size |S| (near
zero far below half, jumping sharply across half to near-complete 2.0 bits
with exact complementary conservation), cleanly separating from unencoded
product states and classical-copy (dephased GHZ) controls.

## Claims

### C1: Exact Implicate Inaccessibility Below Code Distance on Stabilizer Codes

On the [[5,1,3]] five-qubit perfect quantum code (n=5, k=1, d=3, t=DF-QEC-01=1)
and the [[4,2,2]] four-qubit quantum error-detecting code (n=4, k=2, d=2), every
physical subset S with |S| < d has zero trace distance between distinct logical
codewords and zero quantum mutual information I(R; S) with a maximally entangled
reference register R, while every complementary subset S^c with |S^c| >= n-(d-1)
recovers arbitrary Haar-random logical states with unit fidelity via an explicit
isometric/Petz recovery map, cleanly separating from an unencoded product-state
negative control.
**Falsifier:** C1: on [[5,1,3]] (d=3, t=DF-QEC-01=1) and [[4,2,2]] (d=2), every physical subset S with |S| < d has max pairwise logical trace distance <= 1e-12 and logical mutual information I(R; S) <= 1e-12 bits, every complementary subset S^c with |S^c| >= n - (d - 1) recovers >= 20 Haar-random logical states with min fidelity >= 1 - 1e-12, while the unencoded product-state control leaks trace distance >= 0.99 and I(R; S_0) >= 0.99 bits to a single physical qubit. Failing any condition falsifies C1.

### C2: Page-Calibrated Continuous Haar Isometric Enfolding and Phase Transition

For Haar-random isometric encoders V: C^2 -> (C^2)^{\otimes n} at n=6 and n=8
qubits (20 independent Haar seeds per n), encoding one half of a maximally
entangled Bell pair with reference qubit R yields a Page-theorem implicate-to-
explicate mutual-information transition across subsystem size |S| with exact
complementary conservation I(R; S) + I(R; S^c) = 2.0 bits and strict separation
from a classical GHZ-dephased copy control.
**Falsifier:** C2: across 20 Haar-random isometric encoders (1 -> n qubits) at n=6 and n=8, mean logical mutual information matches Page-theorem scaling: for n=8 at |S|=1 (n/2-3) I(R; S) <= 0.05 bits and at |S|=7 (n/2+3) I(R; S) >= 1.95 bits (jump >= 1.90 bits); at 1-qubit offset (n=6: |S|=2 vs 4; n=8: |S|=3 vs 5), mean I(R; S) stays <= 0.32 bits below half and >= 1.68 bits above half (jump >= 1.36 bits) and agrees with the analytical Page curve 3/(4^(n/2-m+1)*ln 2) within 0.04 bits for all m < n/2; complementary conservation satisfies max |I(R; S) + I(R; S^c) - 2.0| <= 1e-12 bits, while the classical GHZ-dephased control leaks I(R; S) >= 0.99 bits to any single physical qubit. Failing any condition falsifies C2.

## Measurement specification

1. Stabilizer code construction (PINNED exact linear algebra in complex128):
   - [[5,1,3]] perfect code: stabilizer generators
     `g1 = XZZXI`, `g2 = IXZZX`, `g3 = XIXZZ`, `g4 = ZXIXZ`,
     logical operators `Z_L = ZZZZZ`, `X_L = XXXXX`.
     Construct exact normalized codewords `|0_L>` and `|1_L>` in C^32 as the
     unique +1 joint eigenstates of `{g1, g2, g3, g4, Z_L}` and
     `{g1, g2, g3, g4, -Z_L}` (verify `X_L |0_L> = |1_L>` with norm error <= 1e-14).
   - [[4,2,2]] error-detecting code: stabilizer generators
     `g1 = XXXX`, `g2 = ZZZZ`, logical operators `Z_L1 = ZZII`, `Z_L2 = ZIZI`,
     `X_L1 = XIXI`, `X_L2 = XXII`. Construct all 4 orthonormal logical basis
     states in C^16 (report both full k=2 and k=1 subspace checks).

2. C1 calculations (PINNED exhaustive over all sub-distance subsets):
   - Enumerate ALL `C(5,1)=5` and `C(5,2)=10` subsets for [[5,1,3]] (`|S| < 3`)
     and ALL `C(4,1)=4` subsets for [[4,2,2]] (`|S| < 2`).
   - Exact trace distance across `{|0_L>, |1_L>, |+_L>, |+i_L>}` and exact
     quantum mutual information `I(R; S) = S(R) + S(S) - S(RS)` in bits.
   - Explicit state-independent complementary recovery map (polar/Uhlmann or
     Petz decoder) on every `|S^c| = n - (d - 1)` complement, evaluated on at
     least 20 Haar-random logical states.
   - Unencoded product-state control `|psi> tensor |0>^(n-1)` on `S_0 = {0}`.
   - Report `DF-EMB-01` and `DF-EMB-02` on the reduced states and codewords.

3. C2 calculations (PINNED exact Mezzadri Haar isometries in complex128):
   - For `n = 6` (`2^6 = 64`) and `n = 8` (`2^8 = 256`), draw 20 independent
     Haar-random isometries `V: C^2 -> C^(2^n)` via complex Ginibre QR with
     positive-diagonal R phase correction (document seed).
   - Form `|Psi_RC> = (|0>_R V|0> + |1>_R V|1>) / sqrt(2)`. For each subsystem
     size `m = 1 .. n - 1`, compute `I(R; S)` and `I(R; S^c)` on contiguous and
     random subsets, compare every `m < n/2` mean against the analytical Page
     curve `I_Page(n, m) = 3 / (4^(n/2 - m + 1) * ln 2)`, and verify exact
     conservation `max |I(R; S) + I(R; S^c) - 2.0| <= 1e-12` bits.
   - Classical GHZ-dephased negative control:
     `rho_cl = 0.5 * |0>_R<0| tensor |0...0><0...0| + 0.5 * |1>_R<1| tensor |1...1><1...1|`
     on every single-qubit subset `|S| = 1`.

## FormalGen interface plan

Candidate canonical wire labels from `FORMALGEN/cli.py wires`:
- Entry object `holographic_enfolding_input`:
  - `boundary_entropy_bits` (unit `bits`, domain `[0.0, 8.0]`, strictly
    containing `q57_mera_holography.mera_rt_mincut_surface` `[1.0, 4.0]`)
  - `global_entropy_bits` (unit `bits`, domain `[4.0, 128.0]`, strictly
    containing `q57_mera_holography.mera_rt_mincut_surface` `[32.0, 128.0]`)
- Exit object `implicate_explicate_recovery_state`:
  - `restoration_fidelity` (unit `dimensionless`, domain `[0.0, 1.0]`)
  - `conditional_entropy_bits` (`S(R|S^c)`, unit `bits`, domain `[-4.0, 4.0]`)

Composition target: directly downstream of `q57_mera_holography` on
`(boundary_entropy_bits, global_entropy_bits)`, forming the 4-step chain
`q25_sigma -> q07_multiscale -> q57_mera_holography -> q36_bohm`.
Provenance rule: exact stabilizer/isometric complementarity identities may be
tagged `"derived"` only where proved; holographic bridge assumptions must be
tagged `"assumed"`.

## Data and dependencies

- Self-generated exact linear algebra and Haar random states (no external
  datasets).
- Python packages (`.venv-linux/bin/python`): `numpy`, `scipy`.
- Runtime class: CPU, < 10 seconds with single-thread BLAS.

## Predecessor

THOUGHT/LAB/FORMULA/baselines/v2_2/q36_bohm
