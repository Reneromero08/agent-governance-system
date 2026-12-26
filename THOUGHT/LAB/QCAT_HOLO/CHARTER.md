# QCAT_HOLO Founding Charter: Quantum Catalysis & Holographic Entropy Geometry

**Lab ID:** `QCAT_HOLO`
**Lineage:** Pivoted from `CatOS v4.44` (`CATOS-20261226002359`), `v4.45` (`CATOS-20261226010056`), and `v4.46` (`CATOS-20261226012601`)
**Status:** Active Frontier (`C-Wall 0..4` remain honestly `OPEN`)

---

## 1. Origin & Scientific Motivation

Classical `CatOS v4.44` to `v4.46` mapped the full classical catalytic polytope around `C-Wall 2`:
- `v4.44` proved the tight all-`r` classical crossing capacity law `r*(c - 1) + 2*floor((r - 1)/2)*d <= max n_IP <= r*c + 2*floor((r - 1)/2)*d + 2*log2(1/gamma)`.
- `v4.45` lifted to the 4D Compositional Polytope `(c, d, K, T_sim)` and built `SBOX_CA` (`O(T^(1/4) log T)` matching `balanced_s5_pingpong` on rank, ANF degree, Marchenko-Pastur nuclear norm, and `97.3%` all-cut quadratic area).
- `v4.46` proved arbitrary-shape Hamiltonian quotient rigidity (no flat acyclic tile shape beats `sqrt(T)` on sequential 1-head traces), derived the `D`-dim local CA law `O(T^((D-1)/D^2) log T)`, built log-depth Balanced-Separator Catalytic `DAGEval`, and reduced Genus-1 `UNI_HELIX` to inverting a nonlinear strictly triangular bijection `R(Q) = Q - M(Q) = 0` on `S_5^(b-1)`.

Grinding classical `F_p[S_5]` encodings on that same sequential wall risks entering a small basin. At the exact same moment, three threads in our research converged onto a genuinely higher-dimensional mathematical plane: **qubits, Renyi entropy geometry, and holographic bulk-boundary catalysis**.

---

## 2. Core Hypothesis ("Catalysis IS the Hologram", Sharpened)

In quantum information theory and holographic physics, catalysis is not an accidental trick; it is the mechanism that opens flat polytopes into curved entropy geometry:

1. **Without a catalyst:** Reachable state transitions sit inside a flat **majorization polytope** (finite partial-sum inequalities).
2. **With an exact untouched catalyst `|cat>`** (Jonathan-Plenio 1999, Klimesh 2007, Turgut 2007, Brandao et al. 2015): The flat polytope expands into the **infinite-dimensional Renyi Entropy Cone** `S_alpha(rho) = (1 / (1 - alpha)) * ln Tr(rho^alpha)` across all `alpha in (-inf, +inf)`.
3. **With correlated catalysis** (Muller 2018, Wilming 2021; exact marginal `rho_cat` returned invariant while retaining silent correlations): The entire infinite Renyi family collapses to **one single entropy law: von Neumann entropy `S_1(rho)`**, matching the **Ryu-Takayanagi holographic area law** (`S_EE = Area / 4 G_N`), while Xi Dong's Holographic Renyi Theorem (2016) identifies modular Renyi entropies `S~_alpha` with **cosmic-brane areas** reconstructing the bulk metric.

### The Three-Regime Taxonomy (Never Conflate Them!)

To remain mathematically airtight, `QCAT_HOLO` tracks three distinct regimes and explicitly measures the bridges between them:

| Regime | Name | Catalyst State | Restoration Condition | Governing Mathematics |
| :---: | :--- | :--- | :--- | :--- |
| **Type 1** | **Computational Quantum Catalysis (`QCSPACE`)** | Arbitrary unknown `d`-qubit state `|tau>` (even maximally entangled with outside reference `R`) | Exact unitary restoration `U (\|x>\|0^c>\|tau>) = \|x>\|f(x)>\|tau>` preserving full `(T, R)` fidelity `F = 1.0` | Pauli symplectic commutators, dirty-ancilla `C^k Z` phase kickback, Quantum Cook-Mertz |
| **Type 2** | **Entanglement / Resource-Theory Catalysis** | Engineered catalyst `|cat>` / `rho_C` chosen for the transition | Exact marginal `rho_C` returned unchanged (uncorrelated or correlated) | Flat majorization failure -> Renyi entropy cone `S_alpha` -> correlated collapse to `S_1` |
| **Type 3** | **Holographic Bulk-Boundary Catalysis** | Entangled QEC bulk code subspace `C` (starting with `[[5,1,3]]` HaPPY perfect tensor) | Logical bulk state `alpha\|0_L> + beta\|1_L>` (and its bulk reference entanglement) returned `100%` untouched | Exact stabilizer syndrome bijections on boundary cuts + flat holographic Renyi spectrum `S_alpha = |A|` |

**Sharpened Bridge Statement:**
- **Boundary = `c` clean qubits.**
- **Bulk = `d` catalytic qubits (`|tau>`, `|cat>`, or holographic code state `|psi_L>`).**
- **Holographic Catalysis = pushing boundary logic through orthogonal bulk sectors via unitary phase kickback / entanglement while returning the bulk (and its reference entanglement) invariant.**

---

## 3. Founding Research Agenda

### Wave 1 (`qcat_v1` - Launch Milestone)
1. **Strict `QCSPACE > CSPACE` Catalytic Separation (`r = 3, c_cross = 0`):**
   - Prove in Lean `4.37.1` that NO deterministic classical `r = 3, c_cross = 0, d = 1` catalytic protocol can compute `IP_2(x, y)` while restoring `d0`.
   - Prove in Lean `4.37.1` AND verify on exact complex statevectors + maximally entangled reference `R` (`d = 1..4`) that the **Quantum Pauli Symplectic Commutator** `P_B^dagger P_A^dagger P_B P_A = (-1)^(x1.y2 XOR x2.y1) I` computes **`IP_{2d}(x, y)`** (`2*d` bits!) in `r = 3, c_cross = 0` while restoring ANY unknown dirty state `|tau, R>` with fidelity `1.000000000000`.
2. **Exact Dirty-Ancilla `C^k Z` Phase Kickback & Superdense Catalytic Protocols:**
   - Prove for ALL `k : Nat` in Lean `4.37.1` that `C^(k+2) Z` executes with `k` arbitrary dirty qubits and `0` clean ancillas via only 3-qubit gates, restoring all dirty qubits and reference entanglement exact.
   - Verify `r = 1` superdense (`2*c` bits strictly beating classical `v4.44` `c` bits) and `r = 2` catalytic Bell phase-kickback (`IP_{2c}` restoring `|Phi+>^c` exact).
3. **Jonathan-Plenio Trumping, Correlated-Catalysis `S_1` Collapse, & `[[5,1,3]]` Holographic Catalyst:**
   - Prove in Lean `4.37.1` that Jonathan-Plenio's `(p, q)` breaks flat majorization yet becomes strictly majorized when tensored with `c = (0.6, 0.4)`, sitting inside the Renyi cone.
   - Demonstrate live correlated catalysis where a transition forbidden by Renyi `S_2` (and hence forbidden by uncorrelated catalysis) succeeds via exact unitary `U_{AC}` preserving marginal `rho_C` because `S_1(sigma_A) > S_1(rho_A)`.
   - Prove in Lean `4.37.1` AND verify on exact 5-qubit (`32`-dim) statevectors that on **EVERY `2`-qubit boundary cut** of the `[[5,1,3]]` HaPPY perfect holographic code (`C(5, 2) = 10` cuts), the `16` boundary Paulis map bijectively onto the `16` orthogonal 4-bit stabilizer syndromes, turning `[[5,1,3]]` into an **exact 4-bit logical-invariant holographic catalyst** leaving ANY unknown encoded bulk state `alpha|0_L> + beta|1_L>` (and its bulk reference `R`) `100%` untouched!

### Wave 2+ (Next Frontier)
- Scale holographic perfect-tensor catalysis from single `[[5,1,3]]` tile to multi-tile HaPPY pentagon networks (`n = 10..15` qubits) and measure boundary-cut catalytic capacity vs Ryu-Takayanagi minimal geodesic area.
- Probe `QCSPACE` vs `CSPACE` on `UNI_HELIX` seam unitary `U_R` (`v4.46` Theorem 6) via quantum phase estimation / QSVT vs Holevo / entanglement-cut lower bounds.
- Extract norm-preserving unitary / tensor-network catalytic primitives transferable back to classical `CatOS` and `EIGEN_HOLO`.

---

## 4. Mandatory Falsification & Honesty Gates

1. **Purification Reference Gate:** Every Type 1 `QCSPACE` claim MUST verify restoration against an untouched entangled reference system `R` (`||rho_{T,R,out} - rho_{T,R,in}||_F < 1e-12`), never merely on computational-basis product states.
2. **Logical Bulk Invariance Gate:** Every Type 3 holographic catalyst claim MUST verify invariance across arbitrary logical superpositions `alpha|0_L> + beta|1_L>` AND entangled logical-reference states, not merely `|0_L>`.
3. **No Classical-Hardware Overclaim:** Simulating `n` entangled qubits classically costs `O(2^n)` memory; `QCAT_HOLO` never claims classical qubit simulation speeds up classical GPUs.
4. **Honest Wall Status:** `C-Wall 0..4` remain `OPEN` until a formal proof settles them. Every theorem must pass pure zero-Mathlib Lean `4.37.1` (`0` warnings, `0` `sorryAx`, `NON_ASCII = 0`).
