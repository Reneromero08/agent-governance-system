# Can the observer align local directions using shared destinations?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B overlap.py --verify
Research-Gate: diagnostic alignment, transfer and finite visibility

Continue [012](EDIT_ROUTE.md). OFF-FRAME for a complexity crossing.
Test exact inference. No tuning. Use all 19 previous panels, three
fresh anonymous networks in the earlier order (seeds 282131..3, home
zero) and a short-period two-layer cubic control with last period 7
and others 17. For every graph keep 012's physical marker. Run both
its original labels and a separate independent permutation of ports
at every station (seed 282130, panel order). Placement follows any
two nonreversing links, with corresponding labels translated in the
simulator to hold the anchor fixed. No geometry, station IDs, frame
translations, period, dimension or family goes to the learner.

* Probe a radius-three neighborhood using the fixed marker, route
  comparisons and recorded entry ports. Reject a reverse match if
  paired ports disagree. Retain the first two layers and how many
  neighbors each pair of second-layer endpoints shares. Withhold
  individual direction assignments and any more distant labels.
* Fix the center's arbitrary frame. Search all neighbor port bijections
  consistent with overlap under 012's alternating translation model.
  Require the reverse edge to match. Use coincident two-hop endpoints
  to derive the linear relations. Require predicted equality and all
  shared-neighbor counts to agree. Keep ambiguity, never pick a
  convenient fit. Record no solution, multiple solutions or a unique
  alignment. Compare with trusting port names and with losing overlap.
* Only after a unique fit, repeat at every distinct site one or two
  steps away. Transport directions along all reduced paths through
  length three. Reject disagreements around loops and inconsistent
  transported relations. Predict which four-step routes coincide
  across different first branches. Test every such pair, and compare
  model volumes at radii 4, 5 and 6 with independent graph search.
  Volume predictions use the center alone. Reject on any error.
* Check all measured classes against independent endpoints, include
  a disabled marker and station renaming, and count setup, discovery,
  travel, reverse-port checks, alignment, validation, retention and
  recovery. Include simpler alternatives. Test whether the anonymous
  networks sustain cubic volume at 8 to 16 and 16 to 32 (both exponents
  within 0.25 of three). Require both predictive alignment and growth
  for a positive 3D result. Seek a counterexample even to a perfect
  local fit. Stop after these checks. No performance promotion.
