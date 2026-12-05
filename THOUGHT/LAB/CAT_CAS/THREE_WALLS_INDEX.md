# THREE_WALLS_INDEX.md -- Plain-English Map of the 3 Walls in CAT_CAS

**Purpose:** One-page front door so humans and agents stop confusing three different "Walls", stop re-deriving already-closed obstructions, and go straight to the live frontier.
**Scope:** Navigation and claim-boundary index only. Does not alter any canonical proof, contract, or claim ceiling.
**Updated:** 2026-12-04

---

## 1. The 3 Walls (Do Not Conflate Them)

| Wall | What It Actually Is | Current Status | Canonical Source | What Would Cross It |
|---|---|---|---|---|
| **Wall 1: Encoding / Information Wall** | The even projection `cos(2*pi*m*d/N)` on `S^1 / sigma` (`phi -> -phi`) makes `d` and `N - d` bit-identical. Any state prepared solely from even public data has `I = 0` with the odd orientation bit (`sin`), regardless of instrument. | **CLOSED (mapped, 347 checks, E1-E218).** Representation wall vs. access wall decided per realization (`D = 0` vs. `sqrt(5)/3` vs. `1`). | `7_decoder/50_phase_bm_cpu/50_7_wall_and_dynamics_audit/papers/THE_WALL_report.md`, `WALL_MAP.md`, `ALREADY_ANSWERED.md` | Not breakable by readout tricks or lifts. Escaping requires a non-public phase/quadrature source or re-encoding around the dihedral HSP fold. |
| **Wall 2: Physical Phenom II "Small Wall"** | Live bare-metal hardware test on `catcas` (AMD Phenom II X6): prove a physical carrier with a second independent operator dimension surviving scalar-replay exclusion, nonseparability, no-smuggle, and `R2` restoration. | **NOT CROSSED (`SMALL_WALL_CROSSED_NOT_PROMOTED`).** Scalar readout confirmed; gain-covariant confirmation retired; query-separated successor & Family 10h tomography blocked. | `7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/SMALL_WALL_STATE.md` | Off the critical path per `DIRECTION_LOCK.md` (QEMU is the machine definition; external bench/Phenom/P0 hardware is not the next step). |
| **Wall 3: Complexity / Master-Key Wall** | Moving a real computational complexity boundary: Door A (`TreeEval in L`, block-call register complexity over `F_2`/`F_q`), Door B (`NC(log n * loglog n) <= CL`, matrix powering `X^k` with `n^O(1)` registers and `O(1)` accesses), or dihedral HSP / space-time compression. | **LIVE FRONTIER.** Clean-space wall beaten inside compiled `Phase-QEMU V14` (`1234:11fe`); published catalytic matrix-powering register records broken in Stages N9-N10 (Lean 4.35.0 proved to `eps = 0.6632 < 2/3` with `Theta(m^4)` registers). No global complexity class moved yet. | `.../neon_catalytic_phase_frontier/CATALYTIC_WORLD_RECORDS_REPORT.md`, `MISSION_MOONSHOT.md`, `phase_qemu_v14/FINDINGS_V14.md` | Door B: beat `X^{t-1}` non-commutatively (or beat symmetric-tensor dimension `C(m^2 + k/2, k/2)` on entries) with `O(1)` accesses & `n^O(1)` registers. Door A: shrink 2-block `P(y,z)` per-child calls & stack with `O(s)` passive registers. |

*(Full base path for the frontier folder: `THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/`.)*

---

## 2. Already Closed -- Do Not Re-Derive

Before building any new harness, read `ALREADY_ANSWERED.md` and treat these as settled:

1. **Readout vs. preparation (Wall 1):** `cos` is even; by the data-processing inequality, no readout or high-dimensional lift extracts `d` vs. `N - d` from public even data (`THE_WALL_report.md`, `E187-E192`: 88/88 public runs at `0.50`).
2. **Grating half-lattice disanalogy (`E18`):** Sampling a classical grating at `k + 1/2` mixes `cos` and `sin` for free; a dihedral HSP coset state cannot be evaluated at a shifted argument.
3. **Hidden cost transfers (`V15`/`V17`):** Catalysis removes state-prep cost (`O(N^2.5) -> O(N^1.5 log N)`) but still loses to classical `O(sqrt(N))` (`Gamma = 0.00136` at `N = 143`); hiding error in exponential cotangent momentum is a forbidden transfer (`V17`).
4. **Software forward shadows (`M257`/`M267`):** In unconstrained RAM, stripping an inverse yields a faster forward shadow (`M257`); commuting Gaussian loops collapse to direct client shadows (`M267`). Any clean-space separation must enforce the clean-register wall (`S_clean = O(1)`), dirty-tape SHA-256 restoration, and non-trivial (non-abelian or internal-cancellation) algebraic work (as enforced in `phase_qemu_v14/`).
5. **Retired external side-tracks (Stage N10):** Custom `GEN5` SAT solver is frozen (scored `21/50` vs. `Kissat 4.0.4` `31/50` on blind SAT-Comp 2024 Main Track); standalone ZK auditor (`T2`) is `KILL`; Stage N5 RSA-2048 (`13.2M` qubits) is behind Gidney 2025 (`< 1M`).
6. **External hardware freeze:** `DIRECTION_LOCK.md` locks QEMU as the machine definition on the critical path. The `P0` bench carrier (`physical_phase_carrier_v1/`) is frozen at build-readiness only; Phenom II voltage/clock telemetry is not a silicon phononic computer (`SILICON_PHONONIC_TARGET.md`).

---

## 3. Where Active Work Lives (Stage N11)

All active research targets **Wall 3 (Doors A and B)** inside `neon_catalytic_phase_frontier/`:

- **Certified baseline:** [CATALYTIC_WORLD_RECORDS_REPORT.md](7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/CATALYTIC_WORLD_RECORDS_REPORT.md) (5 Lean 4.35.0 + `leanchecker` world records across N9-N10: `r=4` scalar `< 0.70` solving Donahue Open Problem 6.2, plus 4 graded-triangular `Theta(m^4)` matrix-powering records down to `eps = 0.6632 < 2/3`).
- **Active Stage N11 tracks (unified block-call register complexity primitive):**
  - `n11_door_b_noncommutative/` -- Free non-commutative algebra `K<X, R_1..R_r, O>` graded universal-register test (`t = 4..6`, no `mu_N` map needed; hit -> Lean non-commutative proof, no-go -> Lean barrier + on-variety ungraded & non-passive / `M_m(K)` checks).
  - `n11_door_b_universal_comm/` -- Exact commutative universal-register linear test (`dim W = t*C(k1+1,2) - C(k1+2,2)`): hunting `N(8) > 23` with all `dim W = 5` registers and mapping `N_max(t, k1)` scaling (`t = 4..6, k1 <= 4`) vs. plateau kill rule.
  - `n11_door_a_treeeval_cal/` -- Modified 2-block `P(y, z)` (`b <= 3, r <= 6` over `F_2` via `Kissat 4.0.4`, plus Cook-Mertz `F_q` and Ben-Or-Cleve controls) with load-bearing passivity (Lemma 8).

---

## 4. Reading Order (Minimum Context Boot)

1. This file (`THREE_WALLS_INDEX.md`) -- 1 page, tells you which wall is which.
2. `DIRECTION_LOCK.md` -- 1 page, locks QEMU as the machine boundary.
3. For Wall 1 history: `7_decoder/50_phase_bm_cpu/50_7_wall_and_dynamics_audit/papers/ALREADY_ANSWERED.md` (5 pages) before touching `STATE_OF_KNOWLEDGE.md` (68 KB).
4. For Wall 3 (active): `neon_catalytic_phase_frontier/CATALYTIC_WORLD_RECORDS_REPORT.md` + `MISSION_MOONSHOT.md`.
5. Ignore the 107 KB `SMALL_WALL_STATE.md`, 737 KB `AUDIO_SIDE_QUEST_ROADMAP.md`, and 798 KB `CLAIM_AUTHORITY_REGISTRY.json` unless explicitly auditing Wall 2 or legacy Audio history.
