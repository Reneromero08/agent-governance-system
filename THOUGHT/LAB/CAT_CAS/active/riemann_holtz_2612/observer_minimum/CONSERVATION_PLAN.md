# Can conserved information select cubic growth?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B conservation.py --verify
Research-Gate: diagnostic prospective transport test with exact counterexamples

Continue [007](CAUSAL.md) and the [standing goal](ENTANGLEMENT_GOAL.md).
OFF-FRAME for a complexity crossing. Use no coordinates in either
anonymous arm. Retain a light-path delay per contact, disjoint endpoints
within each slot and a fixed number of ports per station. Each step is a
local scatter followed by one exchange slot per port without rescattering
until all ports have moved. Compare growth within the same port budget.

Preserve all inner products, including for an input entangled with a
reference. Send one excitation carrying a two-state label through a
fixed finite set of channels. Require local conservation, no resets,
no discarded records, no additional excitations and exact reversal.
Test whether conservation forces paths from the same source to intersect,
whether intersections are sufficient for cubic growth, and whether
a station can still read the signal. Distinguish this from overlap
between the images of different inputs.

* Three ports. Use the real orthogonal rule 2J/3 − I with J all ones.
  Retain the anonymous matching generator and cubic calibration of 007.
  Check whether a lossless one-channel-per-port junction could split
  into both other ports with zero return amplitude.
* Four ports. Test a zero-diagonal orthogonal scatter with equal
  outgoing magnitudes and no immediate reversal. Compare independent
  random matchings with a forced-intersection arm. In that arm the
  first and second pairs of matchings each partition anonymous sites
  into random four-cycles. Require distinct partners. Add the fourth
  internal opposite port matching to the cubic calibration only.
  Seek an exact family with no reconvergence to arbitrary finite
  horizons and a second with repeated intersections. Check symmetry
  across possible starting stations. No infinite extrapolation from fits.
* For both port counts use 3,072, 24,576 and 196,608 sites, seeds
  229000 + N + 100p + j for j = 0,1,2. For each seed and anonymous
  arm draw a graph and one random source. At 24,576 sites also use
  six port positions of the central calibration cell. Start in port
  zero. Retain every step from zero through 16. Count the distinct
  stations visited through t, paths sharing a station and an identical
  output port, instantaneous participation 1/Σ p_site² and local
  detection at probability ≥ 0.01. Compare with incoherent transport
  using squared transition magnitudes. Test doubling slopes over
  1→2, 2→4, 4→8, 8→16. Report saturation.
* Check exact local norms, full reversal, a lost phase control and
  relabeling. Verify independently by explicit path enumeration on
  small networks through eight steps. Stop after this panel. No timing
  benchmark or conclusion about physical spatial dimension from one slope.
