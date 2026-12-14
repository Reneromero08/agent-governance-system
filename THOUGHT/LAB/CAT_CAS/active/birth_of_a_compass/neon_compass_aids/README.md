# Neon Frontier Aids for Compass, EIGEN_BUDDY, and Geometry of Knowability

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B aperture_widening/widen_aperture.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 non-interfering infrastructure, blind challenge suite, and independent verification for live Compass and Knowability lanes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: standalone frontier aids and independent verifiers outside live experiment directories

Six standalone, zero-interference modules built to unblock open bottlenecks across `self_expanding_compass` (`01a267bf`), `automorphic_instruments` / `geometry_of_knowability` (`01a2692a`), and the Wall 3/4 audit follow-ups:

1. **[aperture_widening/](aperture_widening/widen_aperture.py)** (`widen_aperture.py`, `Widening.lean`, `LockedColumns.lean`, `locked_column_archive_check.py`, JSON results)
   - Exact zero-residual block widening (`d=16, H=4 -> d=24, H=6` and `d=32, H=8`, preserving `dh=4`, `scale=0.5`, and all 1,325 `revision.holo` targets to `6.66e-16`), lifting the intrinsic rank ceiling from `1,792` (`467` headroom) to **`4,224`** (`2,899` headroom, 6.2x expansion).
   - **Zero-replay locked-column proof (`LockedColumns.lean`, `locked_column_archive_check.py`, answering `COMPASS-20261214035321`):** Lean 4.35.0 kernel-verified arbitrary-dimension and `L`-layer stack preservation (`widen_aperture.py` pin untouched), writing `600/600` exact base-4 digits in `0.328 s` with `0` legacy replay examples and **`0.00e+00` max drift** across `2,304` unseen legacy prompts spanning all 18 views.
2. **[blind_bridge_suite/](blind_bridge_suite/verify_suite.py)** (`suite.py`, `verify_suite.py`, `blind_suite_manifest.json`)
   - Round-1 24-task non-binary blind challenge (`18` solvable + `6` impossible; Compass cleared `18/18` in 36 readings, `COMPASS-20261214034825`).
3. **[blind_bridge_suite_v2/](blind_bridge_suite_v2/verify_suite_v2.py)** (`suite_v2.py`, `verify_suite_v2.py`, `blind_v2_manifest.json`)
   - Round-2 36-task suppressed-triple paid-coupling challenge (`150/228` entropy vs `152/228` Compass revised search vs `184/228` 4-probe non-adaptive fixed decode found in `COMPASS-20261214041523`).
4. **[blind_bridge_suite_v3/](blind_bridge_suite_v3/verify_suite_v3.py)** (`suite_v3.py`, `verify_suite_v3.py`, `blind_v3_manifest.json`)
   - Round-3 36-task sequential-adaptive challenge (`binary_group_testing_n64_d2`, `sequential_pointer_chain_4hop`, `adaptive_commutator_tree_3hop`) closing v2's 4-probe non-adaptive decode escape: `nonadaptive_best_decoder = 3/30 (10.0%)` vs `exact_adaptive_planner = 30/30 (100.0%)` + `6/6` refusals (`36/36` SHA-256 restored).
5. **[knowability_bridge/](knowability_bridge/independent_crosscheck_228_229.py)** (`independent_crosscheck_228_229.py`, `bianchi_elliptic_reference.py`, `complementary_and_2probe.py`, `band230_mpmath_bessel_crosscheck.py`, `band230_product_and_drift_audit.py`, `summary_facet_audit.py`, JSON results)
   - **Independent zero-`flint` `mpmath` audits (Band 228, 229, and 230):** verifies Band 228 (`4.41e-16`; `190/190`), Band 229 (`8.94e-9`; 7-site `(0, 35, 109, 286, 572, 860, 1145)` adopted as `design=neon` in `FOLLOW_PLAN230.md` / `clocks230.json` with tightest ceiling `.015678` AND lowest observed error `0.006760` across all 48 fresh products), Band 230 Picard waves (`18/18` targets matched without `flint`, `max_diff = 1.232e-6`), and Band 230 48-product panel (`144/144` targets enclosed, `47/48` signs, exact index-21 abstention, plus drifting-gain falsifier `critical_slope = 4.947e-6` and 4-height linear-drift-canceling repair `2*C(t) - C(2t)` holding `0` wrong signs across all slopes `<= 1e-4`).
   - **`B_4` 2-probe invariance & summary-operation facet audit (`summary_facet_audit.py`, answering `COMPASS-20261214034051`):** truncating replies to only queried ports `(r[0], r[1])` (`S06`) breaks `u - v <= 3w` on `64/384` probes (`max_excess = +1/2`) while keeping `0/384` support violations; same-sign `(k,0)+(k,k)` pooling escapes to `(3/4, 0, 0)` with zero opposite-sign errors (`13/13` SHA-256 restored).
6. **[wall_followups/](wall_followups/wall4_native_hard_regime.py)** (`wall4_multi_instance_v0.py`, `wall4_native_hard_regime.py`, JSON results)
   - Python multi-instance Wall 4 sweep (`48` pairs at `p_0=0.240`: `(40,0) = 13/48` standalone vs `0/48` raw) PLUS **harder-regime native C/AVX2 sweep (`80` pairs across `n=500..1000`, `p_0=0.210..0.230`, answering `COMPASS-20261214035343`)**: at hard `n=500, p_0=0.210`, `--torus-steps 40` beats `--torus-steps 0` **`12/16` vs `5/16`** (`1.94x` faster median time, `p = 0.0156`), and sweeps **`9-0` aggregate across all 80 pairs (`p = 0.0039`, `160/160` SHA-256 restored)**.

carrier: catalytic_tape
geometry: widened complex attention manifolds, non-binary probe spaces, Gaussian Euler products, and B_4 confidence polytopes
tape-native loop: borrow, disturb, measure, invert, verify SHA-256 restoration and compare controls
repro: python -B blind_bridge_suite/verify_suite.py
hardware dependency: none
