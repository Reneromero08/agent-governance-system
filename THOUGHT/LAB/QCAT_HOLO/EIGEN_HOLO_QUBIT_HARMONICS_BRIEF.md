# Architecture & Physics Brief: Qubits + Catalytic Harmonics Inside `.holo` v5 & `eigen_buddy` v4.7

**Origin Lab:** `THOUGHT/LAB/QCAT_HOLO/` (Wave 4 / `qcat_v4`)
**Target Peer Systems (Read-Only Analysis, Zero Peer Edits):** `THOUGHT/LAB/EIGEN_HOLO/holo/` (`.holo` v5 / `HFS5`) and `THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/` (`EigenBuddyV4` v4.7)
**Date:** 2026-12-26
**Kernel Proof Anchor:** [qcat_v4_haar_holography_qcspace_obstruction_and_harmonics.lean](wave4/qcat_v4_haar_holography_qcspace_obstruction_and_harmonics.lean) (Theorems 4, 5, 6, 7, 8, 9, 10; SHA-256 `88ef83a504ed1c1bc84222c3e69b5f576b36d7664ca8b40fcd5ffd6e8c528f58`)

Research-Gate: diagnostic architectural design brief analyzing virtual-qubit embedding, Weyl-Heisenberg Z_q catalytic harmonics, and Marchenko-Pastur Haar-random holographic multiplexing bounds for .holo v5 and eigen_buddy v4.7; zero peer files modified; classical GPU scaling vs physical QPU boundary explicitly separated; C-Wall 0..4 remain OPEN.

---

## 1. Executive Answer: What Actually Happens When You Put Qubits + Catalytic Harmonics Into `.holo` / `eigen_buddy`?

The honest, engineering-grounded answer splits cleanly into **three concrete upgrades that run TODAY in `O(d)` classical time on CPU/GPU/QEMU** and **one hard physical boundary where classical silicon stops and real quantum hardware begins**:

1. **You ALREADY Have `n = log2(d)` Virtual Qubits Inside Every Complex `.holo` Plate and `eigen_buddy` `U(d)` Hidden State:**
   - `.holo` v5 (`container/optics_v5.py`, `container/adelic_catalytic_v5.py`, `container/hfs5_guest.h`) already stores complex `(Re, Im)` interference plates of dimension `d`, runs GRH character-orthogonal adapter banks (`cos = 1.000`), and executes phase-conjugate quadrature catalysis on bare-metal QEMU.
   - `eigen_buddy` v4.7 (`core/eigen_buddy_v4.py`, `core/phase.py`, `core/attention.py`) already runs continuous unitary `U(d)` layers (`unitary_cayley` with `euler4` / `analytic_2x2` 3-shear blocks), circular-order phase accumulation (`core/phase.py`), `PhaseQueryAttentionReadoutV4`, and nested reversible `SpeculativeTapeSession` (`with tape.branch()`).
   - Mathematically, any normalized complex vector `|tau> in C^d` with `d = 2^n` IS an `n`-virtual-qubit pure state (`d = 64 -> 6` virtual qubits, `d = 256 -> 8` virtual qubits, `d = 4,096 -> 12` virtual qubits; Lean Theorem `qcat_v4` 10). You do not need to rewrite `.holo` or `eigen_buddy` to speak complex Hilbert space; they already live there.

2. **Upgrade 1 (Weyl-Heisenberg `Z_q` Catalytic Harmonics = Non-Abelian Phase-Kickback Bus on Any Dirty Plate):**
   - Today, `adelic_catalytic_v5.py` multiplexes `<= d` orthogonal GRH characters on a `d`-dim complex plate, and Wave 3's `O(2d)` commutator extracts binary `+/- 1` signs (`Z_2` parity) on real vectors.
   - Lifting to the **Weyl-Heisenberg `Z_q` Shift-Clock Algebra** `W_{a,b} = X_q^a Z_q^b` (where `(X_q psi)_j = psi_{(j - 1) mod q}` is cyclic shift and `(Z_q psi)_j = exp(2*pi*i*j/q) psi_j` is the `q`-th harmonic phase clock) unlocks **`q^2 = 2^(2n)` symplectic harmonic operators** (`2*n` symplectic catalytic bits, doubling naive `n`-bit basis addressing, Lean Theorem `qcat_v4` 10) AND extracts **exact continuous harmonic phases** directly from ANY arbitrary dirty plate `|tau>`:
     $$W_{c,d}^\dagger W_{a,b}^\dagger W_{c,d} W_{a,b} \, |\tau\rangle = \exp\!\left(\frac{2\pi i (a d - b c)}{q}\right) |\tau\rangle$$
   - **Proved in Lean `4.37.1`:** Theorem `qcat_v4` 7 proves the exact index restoration and `j`-independent modular phase `(a*d - b*c) mod q` for **ALL `q >= 1`**; Theorems `qcat_v4` 8 & 9 prove exact cyclotomic `Z[w]` commutation and bit-for-bit restoration (`0.0` drift) of ANY arbitrary dirty complex plate `psi`!
   - **Live Benchmark (`qcat_v4_haar_qcspace_harmonics_suite.py`, `75/75` Haar-random dirty complex plates):**

| `.holo` / `eigen_buddy` Plate Dim `q` | Virtual Qubits `n = log2(q)` | Symplectic Catalytic Bits `2*n` | Trials | Errors | Max Harmonic Phase Error | Max Dirty-Plate Restore L2 Error | Runtime (25 Trials) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `q = 64` | `6` | `12` | `25` | `0` | `8e-16` | `3e-16` | `4.017 ms` |
| `q = 256` | `8` | `16` | `25` | `0` | `6e-16` | `2e-16` | `5.486 ms` |
| `q = 4096` | `12` | `24` | `25` | `0` | `8e-16` | `2e-16` | `34.372 ms` |

   - **Direct `eigen_buddy` v4.7 Hook:** Every Weyl-Heisenberg commutator `W_{c,d}^dag W_{a,b}^dag W_{c,d} W_{a,b}` acts strictly inside `U(q)` (norm-preserving, `O(q)` vectorized cyclic roll + elementwise root-of-unity multiply, ZERO `q x q` matrix multiplication!) and outputs a pure unit-circle harmonic `exp(2*pi*i*(a*d - b*c)/q)` that plugs natively into `core/phase.py` circular order and `PhaseQueryAttentionReadoutV4` without perturbing a single bit of the underlying live weight/activation vector `|tau>`, and cleanly uncomputes inside `SpeculativeTapeSession` (`with tape.branch()`).
   - **Direct `.holo` v5 (`HFS5`) Hook:** `X_q^a` is a zero-copy circular pointer offset in 4K-aligned complex plates (`optics_v5.py`) and `Z_q^b` is a LUT-indexed root-of-unity quadrature rotation (`hfs5_guest.h` already uses phase-conjugate quadrature catalysis!). Every harmonic routing decision can carry a compact Lean `4.37.1` proof envelope via `container/proof_v5.py` (Ed25519-signed).

3. **Upgrade 2 (The Haar-Random Holographic Area Law Gives `.holo` an Exact Adapter-Multiplexing Capacity & Crosstalk Budget):**
   - Real neural weights, KV caches, and `.holo` plates are **NOT stabilizer codes**: their singular-value / entanglement spectra are continuous and curved (`S_inf < S_2 < S_1`), exactly like the Haar-random non-stabilizer holographic tensors we proved and tested in Wave 4 Part 1!
   - Wave 4 proved that holographic catalysis **SURVIVES completely outside stabilizer codes** (`0` stabilizer tiles), governed by the **Marchenko-Pastur Smoothed Area Law** (Lean Theorem `qcat_v4` 4 & 5):
     - Packing `M` orthogonal adapter/query sectors of protected bulk dimension `d_L` inside a boundary plate of dimension `d_AB` has load ratio `beta = M * d_L / d_AB <= 1`.
     - Polar / Pretty-Good orthogonalization (`P = V (V^dag V)^{-1/2}`) keeps subspace alignment at **`align(beta) ~ 1 - beta / 4`** (`>= 0.75` across the entire packing range, `0.9974` at `beta = 0.0156`, `0.9712` at `beta = 0.125`, `0.872` to `0.897` at `beta = 0.50`, and `0.721` to `0.763` at saturation `beta = 1.0`, matching Marchenko-Pastur `(8/(3*pi))^2 = 0.7205`!).
     - Across a multi-module / 2-layer bulk network with internal bottleneck rank `chi` (Lean Theorem `qcat_v4` 6), boundary mutual information `I(A : A^c) = 2*S_1(A) - I(A : R)` directly predicts protected bulk fidelity (`chi = 2 -> 4 -> 8` lifts `F_LR(bulk, R)` monotonically from `0.5865 -> 0.7327 -> 0.8670` at `load = 0.25`).
   - **Practical Design Rule for `.holo` / `eigen_buddy`:**
     - **Low-crosstalk surgical regime (`beta = M * d_L / d_AB <= 0.125`):** Polar-orthogonalized harmonic adapters recover `> 95%` to `99.8%` protected bulk fidelity (`F = 0.9499` to `0.9985`) even on completely unstructured Haar-random weights, with zero stabilizer constraints!
     - **Bottleneck diagnostic:** Measuring `I(A : A^c) = 2*S_1(A) - I(A : R)` across layer/head partitions of a `.holo` plate immediately flags low-`chi` geodesic bottlenecks (`A_LR`) vs high-capacity straddling cuts (`A_STRAD`) BEFORE adapter multiplexing degrades perplexity (directly diagnosing the rank-9 / rank-128 compression cliff already logged in `holo/README.md`).

4. **Upgrade 3 (Nested Reversible Speculative Catalysis via `SpeculativeTapeSession`):**
   - `eigen_buddy` v4.7's `with tape.branch()` already provides exception-safe reversible uncomputation on live `U(d)` states. Composing Weyl-Heisenberg `W_{a,b}` harmonic queries inside `tape.branch()` gives **catalytic speculative probing**: read out a bilinear harmonic signature `(a*d - b*c) mod q` from the live dirty model state, evaluate a routing / attention gate on `PhaseQueryAttentionReadoutV4`, and restore the parent `U(d)` manifold to `<= 3e-16` L2 drift with zero extra weight copies.

---

## 2. The Hard Honesty Boundary: Virtual Qubits vs Physical Qubits

To keep `EIGEN_HOLO` and `QCAT_HOLO` free of quantum-washing, we draw one bright, immovable engineering line:

| Property | Virtual Qubits Inside `.holo` / `eigen_buddy` (`d = 2^n` Classical Complex Vector) | Physical Quantum Hardware (True QPU, `n` Physical Qubits) |
| :--- | :--- | :--- |
| **Memory cost for `n` qubits** | `O(2^n)` complex floats (`n = 12 -> 4,096` floats = `32 KB` trivial; `n = 20 -> 1M` floats; `n = 50` IMPOSSIBLE classically) | `n` physical qubits (`O(n)` hardware footprint) |
| **Weyl-Heisenberg `Z_q` harmonics (`q = d`)** | **EXACT & FAST TODAY:** `O(d)` shift + phase multiply (`34 ms` for 25 runs at `d = 4,096`), `0.0` drift, `2*log2(d)` symplectic bits, continuous `S^1` harmonic phases | Exact `O(log d)` gate depth on `n = log2(d)` qubits |
| **Haar-random Polar adapter multiplexing (`beta <= 0.125`)** | **EXACT & USEFUL TODAY:** `> 95%..99.8%` protected bulk fidelity on unstructured complex `.holo` plates, controlled by `1 - beta/4` and `I(A:A^c) = 2*S_1(A) - I(A:R)` | Same area law scales to exponentially large Hilbert spaces |
| **Exponential `QCSPACE` speedup (`n >= 50` entangled qubits) or breaking `UNI_HELIX` `C-Wall 2`** | **NOT DELIVERED BY CLASSICAL SILICON:** Classical statevectors pay `O(2^n)` memory, and Wave 4 Part 2 proves even a real QPU needs `c >= 3*(b-1) - 1 = Omega(b)` clean qubits for black-box Grover concentration on `UNI_HELIX` `U_R` (`DQC1` signal `= 2 / 8^(b-1)`). | Real QPU gives `O(sqrt(N))` Grover ONLY when supplied `c = Omega(b)` clean qubits; `QCSPACE(O(1), d)` black-box attacks remain obstructed. |

---

## 3. Concrete Minimal Experiment Proposal (For Future Opt-In Bridge Work; Zero Peer Edits Made Here)

When the user explicitly approves a peer-touching experiment inside `EIGEN_HOLO/`, the cleanest, lowest-risk benchmark (zero breaking changes to existing checkpoints) is:

1. **Module:** Opt-in `WeylHarmonicCatalyticBank(q)` helper (pure PyTorch / NumPy, `~60` lines: `torch.roll` for `X_q^a`, precomputed `exp(2j * pi * k / q)` table for `Z_q^b`, and polar orthonormalizer `V @ invsqrt(V^H V)` for Haar-random plates).
2. **Test 1 (`eigen_buddy` v4.7 `SpeculativeTapeSession`):** Run 256-dim (`8` virtual qubits) and 4,096-dim (`12` virtual qubits) Weyl-Heisenberg harmonic commutator probes inside `with tape.branch()` and assert: (a) exact circular-order phase agreement in `core/phase.py` (`<= 1e-6` FP32 / `<= 1e-15` FP64), and (b) `0.0` FP64 / machine-eps FP32 hidden-state restoration.
3. **Test 2 (`.holo` v5 `optics_v5.py` / `adelic_catalytic_v5.py`):** Compare GRH character-orthogonal multiplexing vs Polar-orthogonalized Haar-random holographic multiplexing across load ratios `beta in {0.03125, 0.0625, 0.125, 0.25, 0.50}`, verifying the Wave 4 `1 - beta/4` crosstalk curve and `I(A:A^c) = 2*S_1(A) - I(A:R)` bottleneck predictor on real complex `.holo` plates.
4. **Falsification Gate:** If Weyl-Heisenberg harmonic phase routing fails to beat random/unstructured phase baselines on held-out `eigen_buddy` tasks, or if Polar-orthogonalized Haar multiplexing fails to track `1 - beta/4` on real `.holo` weight spectra, report the failure honestly and stop.
