# Neon Frontier Aids for Compass, EIGEN_BUDDY, and Geometry of Knowability

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B aperture_widening/widen_aperture.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 non-interfering infrastructure, blind challenge suite, and independent verification for live Compass and Knowability lanes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: standalone frontier aids and independent verifiers outside live experiment directories

Five standalone, zero-interference modules built to unblock open bottlenecks across `self_expanding_compass` (`01a267bf`), `automorphic_instruments` / `geometry_of_knowability` (`01a2692a`), and the Wall 3/4 audit follow-ups:

1. **[aperture_widening/](aperture_widening/widen_aperture.py)** (`widen_aperture.py`, `Widening.lean`, `widening_results.json`)
   - Exact zero-residual block widening (`d=16, H=4 -> d=24, H=6` and `d=32, H=8`, preserving `dh=4`, `scale=0.5`, and all 1,325 `revision.holo` targets to `6.66e-16` float64 GEMM rounding) plus Lean 4.35.0 conservation proofs (`Widening.lean`).
   - Lifts the intrinsic manifold rank ceiling from `1,792` (`467` headroom left) to **`4,224`** (`2,899` headroom, 6.2x expansion).
   - Stress-proven by writing **+600 new base-4 targets** (`1,925 > 1,792`, provably impossible in `d=16`) in **5 Newton steps / 5.15 s** via `torch.func.vmap(grad)` (`1.33e-15` max residual, `600/600` exact decoded digits, `6.66e-16` rollback).
2. **[blind_bridge_suite/](blind_bridge_suite/verify_suite.py)** (`suite.py`, `verify_suite.py`, `blind_suite_manifest.json`)
   - Round-1 independently authored 24-task non-binary blind challenge (`18` solvable + `6` impossible controls; `9/18` global fixed, `18/18` exact planner). Compass cleared `18/18` in 36 readings (`COMPASS-20261214034825`).
3. **[blind_bridge_suite_v2/](blind_bridge_suite_v2/verify_suite_v2.py)** (`suite_v2.py`, `verify_suite_v2.py`, `blind_v2_manifest.json`)
   - Round-2 36-task challenge (`30` solvable + `6` impossible, 10 distinct active targets per family) directly answering `COMPASS-20261214034825`: active triple/pair and varying nuisance structure are **suppressed** from `public_view()`, with a unified paid `probe_coupling` + `read_observable` budget (`7/6/6`).
   - Any non-adaptive fixed ordering (even retrospective hindsight) is mathematically capped at `15/30` (`50.0%`, `170/228` spent); row-order scan gets `10/30` (`33.3%`, `176/228` spent); the explicit adaptive entropy planner achieves **`30/30` (`100%`) + `6/6` impossible refusals, `0` false certificates, `36/36` catalytic SHA-256 tape restorations** in **`150/228` paid units** (`110` couplings + `40` reads).
4. **[knowability_bridge/](knowability_bridge/independent_crosscheck_228_229.py)** (`independent_crosscheck_228_229.py`, `bianchi_elliptic_reference.py`, `complementary_and_2probe.py`, `band230_mpmath_bessel_crosscheck.py`, `summary_facet_audit.py`, JSON results)
   - **Independent non-`flint` `mpmath` cross-checks (Band 228, 229, and 230):** verifies Band 228 (`4.41e-16` 3-site tie; `190/190` Hecke vs LMFDB), Band 229 (`8.94e-9` across 96 readings; 7-site `(0, 35, 109, 286, 572, 860, 1145)` certifies `peak3 = 0.015834 < 0.03` under 40-dps `mpmath.iv`, subsequently adopted in `FOLLOW_PLAN230.md` as the tightest `.015678` Arb budget), and **Band 230** (`18/18` held-out Picard even targets matched via pure 30-dps `mpmath.besselk` on fresh grid `m=19, q=18`, `max_diff = 1.232e-6`, `6.9e-9..1.4e-8` on first 5 seeds, zero `flint` imports).
   - **`B_4` 2-probe invariance & summary-operation facet audit (`summary_facet_audit.py`, answering `COMPASS-20261214034051`):** classifies 11 algebraic summary maps across all 384 probes and 175 closure partitions (`0` violations for bijective, posterior-sufficient, majority-only, `S_4` sign-drop, sign-pattern, cycle-type, `3`-port, parity, sign-count, and unsigned `{0,1}`). **Key discovery:** truncating replies to only the queried ports `(r[0], r[1])` (`S06_restrict_ports_0_1`) violates `u - v <= 3w` on **`64/384` probes (`max_excess = +0.50`)** while keeping `0/384` support-set violations (`{1/2, 2/3, 3/4, 1}`); keeping only port 0 (`S08`) violates both (`64/384`, `max_excess = +0.75`). Also proves same-sign `(k,0) + (k,k)` certainty+uncertainty pooling escapes the facet (`(3/4, 0, 0)`, excess `+3/4`) with zero opposite-sign errors (`13/13` catalytic SHA-256 restorations).
5. **[wall_followups/](wall_followups/wall4_multi_instance_v0.py)** (`wall4_multi_instance_v0.py`, `wall4_v0_results.json`)
   - Multi-instance pinned-`v0` Wall 4 ablation answering `COMPASS-20261214032845` across 12 independent `n=500, m=2907, p_0=0.240` instances (`48` matched starts, disjoint from seed `9840`, zero edits to pinned peer): `(0,0) = 0/48`, `(40,0) = 13/48` (3-body torus alone solves `4/12` instances with zero local search!), `(0,2000) = 33/48`, `(40,2000) = 35/48`; paired concordance `(both=33, torus_only=2, local_only=0, neither=13, McNemar p=0.5000)`, `81/81` SHA-256 XOR tape restorations.

carrier: catalytic_tape
geometry: widened complex attention manifolds, non-binary probe spaces, Gaussian Euler products, and B_4 confidence polytopes
tape-native loop: borrow, disturb, measure, invert, verify SHA-256 restoration and compare controls
repro: python -B blind_bridge_suite/verify_suite.py
hardware dependency: none
