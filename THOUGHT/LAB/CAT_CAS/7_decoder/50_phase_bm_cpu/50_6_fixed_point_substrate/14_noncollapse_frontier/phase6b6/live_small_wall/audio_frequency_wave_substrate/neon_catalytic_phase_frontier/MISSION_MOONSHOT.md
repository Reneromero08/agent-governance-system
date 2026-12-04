# CAT_CAS Lab Mission & Moonshot Charter

**Branch:** `neon/catalytic-phase-frontier`  
**Date:** 2026-12-03  
**Epistemic Bar:** Strictly `L4-L5` verified claims (mechanical code/witness verification, independent verifiers, or Lean 4 multi-kernel proof). Conjectures (`L6-L7`) and philosophical metaphors (`L8`) are explicitly fenced off from empirical results.

---

## 1. The Highest Achievable Goal (Abstracted)

> **Mission:** Build an independently verified, general-purpose **Algebraic-Spectral-Catalytic Complexity Reduction Engine** that takes hard combinatorial, algebraic, cryptographic, and space-bounded problems and systematically collapses their effective search or memory complexity by discovering and executing exact structural invariants across three coupled substrates:
> 1. **Reversible Catalytic Space Compression** (borrowing dirty state, computing through exact non-abelian / roots-of-unity / algebraic-register invariants, restoring the substrate byte-identically).
> 2. **Non-Local Spectral & Continuous-Phase Dynamics** (lifting discrete search onto smooth manifolds `T^n`, `S^2` and linear/nonlinear cavity operators `B_NB`, Bethe Hessian, 1-RSB `rSP`, and catalytic cluster tunneling).
> 3. **Exact Algebraic Subspace Collapse & Automated Discovery** (`GF(2)` RREF, Tarjan SCC, BVE, Schur-complement / Macaulay / Frobenius / low-rank tensor contraction, paired with automated search for new algorithms and machine-checked Lean 4 proofs).

### Why This Sits Above Any Single Problem (Without Violating Mathematical Reality)
- **What is mathematically impossible (excluded):** Breaking `P != EXP` (Time Hierarchy Theorem) or solving the Halting Problem (Turing 1936).
- **What is almost certainly out of reach as a direct target (held strictly as an open asymptotic horizon, NOT a claimed destination):** Proving worst-case `P = NP`, `P = #P`, `P = BQP`, or `P = PSPACE`.
- **What IS the hardest, highest, genuinely achievable moonshot:** Pushing the **practical and theoretical boundary** of how far unified catalytic, spectral-cavity, and algebraic-subspace reductions can shrink real worst-case exponents (toward `2^{o(n)}`), clean workspace (`O(sqrt(t log t))` and tight catalytic powering exponents), glassy phase transitions (below the Kesten-Stigum threshold), and nonlinear finite-field algebraic systems — **verified against external SOTA solvers, published records, and machine-checked kernels.**

Every major recent breakthrough outside the lab points to the exact same core thesis: brute-force search loses to **exact symmetry and low-rank/algebraic subspace collapse** (e.g., `eth/`'s `SWAP = I - 2 * P_singlet` `2^{o(n)}` `#3-SAT` contraction, `lattices/`'s quasi-polynomial quantum Module-LWE, MiniMax's Frobenius Schur-complement `42 PB -> 58 MB` collapse on `LOCKER`, and Donahue's passive catalytic register powering bounds).

---

## 2. Verified Foundation Already Banked (`neon/catalytic-phase-frontier`)

Everything below is already compiled (`-O3 -Wall -Wextra -Werror`), independently verified, and locally committed (`0d25dbe61`, `70833b9e0`):

| Stage | Core Result | Independent Verification |
|---|---|---|
| **N1 (`n1_catalytic_phase_dft/`)** | Catalytic Phase-DFT (`N=1,048,576`, `12` clean regs): `20.73x` ops / `29.40x` wall vs optimal Bailey-1; Convolution `152.75x` ops / `85.39x` wall (`M257` broken: drop-inverse `0/1024`). | `73/73` Python checks PASS |
| **N2 (`n2_catalytic_holo_treeeval/`)** | Single-scalar Cook-Mertz arbitrary nonlinear TreeEval (`51.20x` clean leverage) + bilinear Matrix TreeEval (`2,048.0x` clean leverage, `65.6x` faster than Savitch). | `100%` PASS (`140/140` adversarial controls) |
| **N3 & N4 (`n3_n4_nonabelian_and_williams/`)** | Non-abelian `S_5`/`SL(2,F_p)`/`SU(2)`/`UT(3,F_p)` escape `M267` (`7,840/7,840`, `MCC=1.000` vs `0/4,106,368` abelian); Williams `O(sqrt(t log t))` simulator empirical `t^{0.4462}` (`R^2=0.9995`, `655.4x` clean compression). | `43/43` Python checks PASS |
| **N5 (`n5_zero_scratch_lazy_reduction/`)** | Exact Toffoli/CNOT/X zero-scratch dirty-ancilla lazy reduction solving DeepSeek `E228` (`4,115` logical / `13.20M` physical qubits, `-6.54M` physical vs Design A, `0.86x` CCX). | `104/104` exhaustive `n=8` + `32/32` RSA-2048 |
| **N6 (`n6_physical_wave_catalysis/`)** | Active `S^1` limit-cycle expands continuous Cook-Mertz `h=6` noise ceiling `52x`; twin-arm PCM mesh eliminates `4.77 dB` catalytic SNR penalty and specifies `M272` enrollment (`sigma_diff <= 1e-4 rad`). | `8/8` physics/RK4/statistical gates PASS |
| **Phase-QEMU V14 (`phase_qemu_v14/`)** | Real compiled QEMU 10.2.4 PCI device (`1234:11fe`) hardware-enforcing `C5`, `M257`, `M267`, atomic SHA-256 restoration, and irreversible `LIFE_SHAM` across QMP live migration. | `7/7` QTest + QMP suites PASS |
| **N7 (`n7_pnp_toroidal_3sat_hillclimb/`)** | Multi-generation 3-SAT campaign (`4866d1764` `77/268` -> pure ODE `GEN1A` `208/268` -> zero-CDCL `GEN2` `326/397` -> unified `GEN3` **`395/397` SAT + `30/30` UNSAT**). Exact 3-SAT Ihara-Bass Bethe Hessian + `sigma = lambda_1 / lambda_2` gating gives **`N^{0.89}`** up to `n = 5,000` on zero-bias Barthel glassy 3-SAT (`43ms`). Exponential wall honestly recorded on `24–32 bit` factoring (`2^{0.36 b}`). | **`2,239/2,239`** witnesses PASS, `0` FP, `234/234` `p*q==N` |

---

## 3. The Five-Tier Moonshot Ladder

### Tier 1 — External Reality Check & Immediate Frontier Records *(Active Now in Stage N8)*
1. **`N8-A` (External SOTA & Below-Kesten-Stigum SAT):** Benchmark directly against compiled external **`Kissat`** and an **8-lane AVX2 `DMM_BEARDEN`** SIMD-matched control; attack quiet-planted 3-SAT **strictly below the Kesten-Stigum spectral threshold** (`p0 = 0.105..0.14 > p0_KS = 0.1017`, where linear Bethe Hessian goes blind) and unplanted 3-SAT up to `n = 1,000`.
2. **`N8-B` (Catalytic Register Powering World Record):** Attack Alexander Donahue's Nov 27, 2026 Palomar-registered bound (`log_13 8 = 0.810714`) via exact symbolic/modular search over nonlinear `v^b` outputs, bidirectional Hénon/Feistel `u <-> v` catalytic updates, and direct 4-register base steps — aiming for a strictly lower, symbolically exact, Lean-4-ready exponent (or an exact formal obstruction theorem).
3. **`N8-C` (Real Finite-Field Algebraic Cryptanalysis):** Attack the frozen KoalaBear Poseidon (`p = 2^{31} - 2^{24} + 1`, width `t = 16`) `CICO` and `Zero-Test` ladders using exact partial-round bypass affine subspaces, KoalaBear NTT polynomial arithmetic, Cantor-Zassenhaus root-finding, and Schur-complement / Macaulay degree collapse.

### Tier 2 — Referee-Proof Publication & Machine-Checked Registration
- Publish clean, strictly `L4-L5` manuscripts (zero speculative `L8` claims) with multi-seed confidence intervals, SIMD-matched controls, and external binary comparisons (`Kissat`, `CaDiCaL`, `CryptoMiniSat`, official `DMM`).
- Register any newly proved catalytic register bounds or algebraic theorems as zero-sorry Lean 4 proofs verified by independent kernels (`lean` + `nanoda` / Palomar standard).

### Tier 3 — The Unified Reduction Compiler (`Master-Key Architecture`)
- Move from separate per-domain scripts to one **problem-agnostic structural analyzer and dispatcher**:
  - Input: raw CNF, finite-field polynomial system, straight-line reversible circuit, or lattice/MinRank instance.
  - Step 1 (Zero-Cheat Invariant Diagnosis): measure linear/parity rank (`GF(2)` / `F_p`), spectral gap (`sigma = lambda_1 / lambda_2` of `B_NB` / Bethe Hessian), local loop density, algebraic degree profile, and clean-vs-dirty workspace ratio.
  - Step 2 (Exact Contraction): strip all exact linear, equivalence (`SCC`), bounded-variable (`BVE`), Schur-complement, and symmetry-orbit subspaces first.
  - Step 3 (Non-Local Continuous / Cavity Relaxation): run spectral-seeded `rBP`, 1-RSB `rSP`, or manifold-phase (`T^n` / `S^2`) catalytic cluster tunneling on the contracted nonlinear core.
  - Step 4 (Complete Verification & Proof): certify every witness unconditionally (`0` false positives) or emit a complete UNSAT / obstruction proof.

### Tier 4 — Sustainable External Impact & Revenue Alignment
- Keep external targets **strictly aligned** with the engine (no off-mission distractions like computer vision or generic LLM tuning):
  - High-performance C/AVX2/GPU hybrid SAT/CSP/ZK-circuit auditing & formal-verification tooling (benchmarked cleanly against `Kissat`/`Z3`/`Gurobi`).
  - Research grants, fellowships, and collaborations anchored by verified `L4-L5` publications and Lean 4 artifacts.
  - Targeted constructive mathematical/cryptographic bounties directly attackable by the engine (active algebraic/lattice/ZK challenges and SAT-constructible Erdős bounties).

### Tier 5 — The Asymptotic Horizon (Testing the Real Edge of Complexity)
- Push three open theoretical questions with mechanical rigor:
  1. **Below-KS & Short-Loop Cavity Collapse:** Can higher-order Kikuchi / region-graph / tensor-network cavity fields (`SWAP = I - 2 * P_singlet` low-rank cuts) penetrate below the Kesten-Stigum threshold and reduce nonlinear arithmetic circuit exponents?
  2. **Bournez-Graça-Pouly Instanton Deadline:** Measure rigorously whether any bounded-drift smooth manifold ODE achieves uniform polynomial instanton-descent time on adversarial short-loop families, or pin down the exact stiffness/dynamic-range lower bound where it fails.
  3. **Catalytic Time-Space Frontier:** Map the sharpest achievable powering and branching-program exponents across `3`, `4`, and `k` catalytic registers, and pair catalytic space compression with real physical wave substrates (`M272` once hardware is explicitly authorized).

---

## 4. Non-Negotiable Epistemic Rules (Anti-Crank Charter)

1. **Zero Cheating / Zero Smuggling:** Every solver and attack sees only the raw public problem instance. No filenames, metadata, or planted witnesses ever enter any solver.
2. **Independent Exact Verification:** Every SAT witness is re-verified in pure Python against raw DIMACS; every factoring witness checks `1 < p, q < N` and `p * q == N`; every catalytic identity checks exact formal polynomial equality in `Q[o, u, v, x]`; every Poseidon witness checks bit-exact against the frozen official verifier.
3. **Real External Baselines:** Never celebrate beating a toy baseline. Always race against compiled external SOTA (`Kissat`, `CaDiCaL`, `CryptoMiniSat`) and compute-matched controls (`DMM_BEARDEN_8LANE`).
4. **Honest Boundaries Over Hype:** Report every wall, timeout, and exponential fit as prominently as every win. Never label an `L4-L5` empirical result as `P = NP`, broken deployed cryptography, or `L8` metaphysics.
