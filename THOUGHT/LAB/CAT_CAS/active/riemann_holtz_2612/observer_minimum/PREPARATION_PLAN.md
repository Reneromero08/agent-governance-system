# Does charging for coordination close the hierarchy?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B preparation.py --verify
Research-Gate: diagnostic preparation bounds and charged circuit tests

Continue [005](RESOLUTION.md) and the [standing goal](ENTANGLEMENT_GOAL.md).
OFF-FRAME for a complexity crossing. Keep λ_a = 1/a, the unmarked phase
write and signed Z reply. A k-site predictor fails if equal marginals
through k hide a gap greater than 2ε. Separate initial correlation order,
number of readable outcomes and physical dimension.

Start from product inputs. Count arbitrary-address one- and two-spin
unitaries, parallel layers of disjoint gates, preparation width including
helpers, and the maximum number of output sites influenced by one input.
Count exchange links, integrated interaction norms, control precision,
write, measurement, reset and independent repetitions. Give a digital
implementation bound if using an ideal concurrent interaction. State
what would change with a free correlated source, broadcast, postselection,
or an uncharged resource. No device timing or energy measurement.

* Predict a uniform ceiling at bounded preparation depth even if width
  grows. Seek an exact bound and a robust bound using the variance of
  the weak tail in 005. For fixed horizon and nonzero gap, test whether
  the required coordinated group and total preparation grow at least
  exponentially with hidden order. Give explicit budgets at T = 1.7
  and ε = 0.1. Compare with the actual large example in 005. Count
  preparation of its coherent groups and flags, including workspace.
* Construct one explicit two-spin circuit family for 1 through 4 blocks
  of four spins. Fan out one phase choice and locally encode an orthogonal
  pair of block singlets as in the [004 precursor](orientation_rank.py).
  Mark the first and third spin of each block except the last, whose
  corresponding sites send and receive. Compare plus and minus branches
  with a dephased control. Predict equal data through order 2g − 1
  for g blocks. Test at 0, 1.4, π/2, 1.7, π and 2π. Retain weak effects.
  For g > 1 remove the last perturbation as a null control.
* Cross-check direct propagation against the reduced recurrence to 1e-9.
  Check circuit amplitudes, singlet sector, single-site transition
  matrices, interaction cost identities and the variance inequality.
  Check every prefix truncation against the tail certificate. Include
  a fresh independent transfer circuit per size with seed 190700 + g,
  using random singlet pairings and two layers of random partial swaps.
  Seek failure of the bounds on all panels. No tuning or speed claims.
* Charge each time point separately. Target an additive 0.1 response
  estimate with at most 5% failure per estimate. Split error equally
  between sampling and implementation. Report separate guarantees for
  exact inputs and finite controls. Stop after these tests.
