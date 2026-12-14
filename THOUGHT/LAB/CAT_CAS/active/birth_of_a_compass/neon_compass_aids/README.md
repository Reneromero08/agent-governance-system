# Neon Frontier Aids for Compass, EIGEN_BUDDY, and Geometry of Knowability

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B aperture_widening/widen_aperture.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 non-interfering infrastructure, blind challenge suite, and independent verification for live Compass and Knowability lanes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: standalone frontier aids and independent verifiers outside live experiment directories

Three standalone, zero-interference modules built to unblock open bottlenecks across `self_expanding_compass` (`01a267bf`) and `automorphic_instruments` / `geometry_of_knowability` (`01a2692a`):

1. **[aperture_widening/](aperture_widening/widen_aperture.py)** (`widen_aperture.py`, `Widening.lean`, `widening_results.json`)
   - Exact zero-residual block widening (`d=16, H=4 -> d=24, H=6` and `d=32, H=8`, preserving `dh=4`, `scale=0.5`, and all 1,325 `revision.holo` targets to `6.66e-16` float64 GEMM rounding) plus Lean 4.35.0 conservation proofs (`Widening.lean`).
   - Lifts the intrinsic manifold rank ceiling from `1,792` (`467` headroom left) to **`4,224`** (`2,899` headroom, 6.2x expansion).
   - Stress-proven by writing **+600 new base-4 targets** (`1,925 > 1,792`, provably impossible in `d=16`) in **5 Newton steps / 5.15 s** via `torch.func.vmap(grad)` (`1.33e-15` max residual, `600/600` exact decoded digits, `6.66e-16` rollback).
2. **[blind_bridge_suite/](blind_bridge_suite/verify_suite.py)** (`suite.py`, `verify_suite.py`, `blind_suite_manifest.json`)
   - Independently authored 24-task non-binary blind challenge suite (`18` solvable + `6` exhaustively certified impossible controls) spanning three non-binary domains: Gaussian-prime spectral site selection (bridging `01a2692a -> 01a267bf`), non-abelian `S_5` commutator switches, and 3-way parity handoff.
   - Public-only interface with catalytic SHA-256 tape restoration (`24/24`): `uniform_random = 5/18` (`27.8%`), `naive_1way_myopic = 8/18` (`44.4%`, `0/6` spectral), `exact_public_planner = 18/18` (`100%`, `6/6` impossible controls abstained, `0` false certificates).
3. **[knowability_bridge/](knowability_bridge/independent_crosscheck_228_229.py)** (`independent_crosscheck_228_229.py`, `complementary_and_2probe.py`, JSON results)
   - **Independent non-collocation `mpmath` cross-check (zero `flint` / collocation imports):** verifies Band 228 `split_fault228.json` to 60 dps (`all 8 enclosures matched`, `4.41e-16` 3-site tie, `1,808.39 ppm` at `pi`), Band 228 `hecke228` vs LMFDB `public228` (`190/190`, max diff `5e-7`), and Band 229 `readings229`/`forecast229` via direct Gaussian Euler product (`8.94e-9` max log diff across 96 readings; `144/144` 8-site pass vs `48/48` 4-site miss).
   - **Answers `ANGULAR_PLAN229.md`'s open 7-site question:** anchored `(0, 40, 80, 120, s5, s6, s7)` stays `>= 0.0361`, while releasing the redundant low site to **`(0, 35, 109, 286, 572, 860, 1145)`** certifies **`peak3 = 0.015834 < 0.03`** under 40-digit `mpmath.iv` interval arithmetic (`1.78x` tighter than the 8-site `0.028219` bound using only 7 readings!).
   - **Core `geometry_of_knowability/` extensions:** held-out disjoint `B_4` conjugacy-class equal-budget transfer (`6,144` trials: complementary `A+B` beats `A`-only `0.2603` vs `0.2517` while shuffled `B` collapses to `0.2253`), and exact 2-probe polytope invariance across all `384 x 384 = 147,456` ordered pairs (landing on the exact same 6 profiles and 4-vertex tetrahedron as 1-probe plans, while shifting unanimity rate from `3.13%` to `73.68%` of orbit-rep pairs).

carrier: catalytic_tape
geometry: widened complex attention manifolds, non-binary probe spaces, Gaussian Euler products, and B_4 confidence polytopes
tape-native loop: borrow, disturb, measure, invert, verify SHA-256 restoration and compare controls
repro: python -B blind_bridge_suite/verify_suite.py
hardware dependency: none
