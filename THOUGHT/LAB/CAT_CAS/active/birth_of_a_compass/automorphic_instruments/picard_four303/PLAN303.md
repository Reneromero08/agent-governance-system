# Study 303. Fourth moment at Gaussian norm 32045

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify303.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discriminate shared branch laws using a fourth arithmetic moment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: held-out 32045 shell at the 18 Study 302 locations
OFF-FRAME: conditional comparison of two specified numerical moment models

Research-Gate: diagnostic single prospective measurement. No optimization, tuning, extra bands or retries of the scientific design. Keep unresolved and negative results. Same 18 candidates as [302](../picard_gas302/STUDY302.md), new frequency outside both spatial bases. The forecast was selected by separation on the earlier band, so retain all 36 packets. No claim of blind selection of the hypothesis.

## Precommitment

Use [four302.json](../picard_gas302/four302.json) at afe520beb (SHA256 8fa76927fe9498bf4c1ad7f2ba9290c15e87c82b6df02feae8b4ea3a4ffe9251). Freeze packet 20 as the primary measurement and report every level in both angular channels 4 and 12. Target F at 5 × 13 × 17 × 29. Z is a common real latent multiplier with the first three moments 0,1,0. Equal signs ±1 predict fourth moment 1. A central mass 1/2 and equal remaining masses at ±√2 predict 2. Compare both with identical tolerance. Also report the zero-fourth-term ablation and cyclic misbinding within channel. No change after measurement.

Strip locations from the two pinned 302 searches, no packet key or coefficients. Use separate guarded spatial measurement and comparison processes. No forecasts, old fits, or product formulas as measurement inputs. Enumerate all integer addresses a>b>0 with a²+b²=32045 without prime factorizations or angular weights. Solve the even wave on two low-radius grids. Project its folded spatial values onto each high-frequency orbit with shared quadrature, seal these raw coefficients before grading. Use the 302 primary (28,53) and secondary (30,58) solves with their own centers. On A use a triangular midpoint rule with q=317 at height r/(2π√32045). On B use q=361 at height (r−2)/(2π√32045) and a full quadrant cosine transform via symmetry. Test basis normalization and leakage from low modes. Check the fast radial evaluation against the original kernel. The no-fold projection of retained modes must vanish by discrete orthogonality.

Require 18 matched locations with Δr <10⁻⁷, both fit residuals <10⁻⁶, kernel check <10⁻⁷, basis and fast evaluation checks <10⁻⁹, and per-address and angular spread <10⁻⁴. Use a fixed absolute radius 10⁻⁴ around each grid reading for model compatibility. A decisive call needs both readings within radius of exactly one forecast and both outside the other. A level needs the same verdict in both channels. Require a decisive primary and at least 17/18 consistent levels favoring the same model, with at most 9/18 passes each for cyclic and zero-term controls. Report conflicts and both models symmetrically. A grid failure blocks the panel claim. Radius is an empirical stress budget without rigorous coverage.

## Deeper check

The signed fourth-term loading is the three-branch prediction minus the two-branch prediction. Map each observation to a scalar fourth moment by interpolation. Report its sensitivity, the common interval for both channels and both grids at each level, and the panel intersection. Test a second invariant on the eight raw coefficients. Index them by conjugation choices on four primes modulo global reflection. Form their Walsh averages H over even subsets. In the shared scalar family, H_empty H_all = E[Z⁴] H_ij H_kl on every complementary pair partition. Report all three cross products for both grids. Avoid division where the product is small. This diagnostic reuses the same measurements. It cannot replace the primary.

One reduced-priority CPU thread per stage, one full run and byte replay. Count both fits, folding, projections, audit, controls and replay. Prior scans and forecast construction are inherited costs. No existence, completeness, universal branch count or independent physical data claim.

Carrier: software_orbit
Geometry: angular fourth moments and complementary products of reflection coefficients
Tape-native loop: regenerate both shells and verify the frozen predictions
Repro: bash ../compass_cpu.sh -O -W error verify303.py --check
Hardware dependency: none
