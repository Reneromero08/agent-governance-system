# Can the shape of an ambiguity reveal what distinguishes its members?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a hidden distinction between specified alternatives from the geometry of anonymous interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: classical simulation of detector responses in finite binary codes with an explicit locality assumption

In [the previous study](../constructing_a_quotient/REPORT.md)
the detector readout left exactly one further logical distinction
on all 16 settings. Reading an unknown error's hidden effect from
detectors alone is impossible there. The new question concerns
two **specified** patterns with identical readings. Given both
patterns and detectors' responses to individual interventions,
can the Compass predict whether their logical effects differ?

## Hypothesis and possible failure

Let H be the anonymous response map recovered by the earlier reader.
Assume a nonzero linear logical distinction on K = ker H. Hypothesize
that changes in K involving very few records have no logical effect.
The reader is to exhaust the relations of each order 1, 2 and 3.
Let T be their cumulative span. Consider all nonzero linear maps
on K that vanish on T. Adopt the first order at which exactly one
such map survives. Preserve all alternatives or report a contradiction
if no order singles one out. Report dimensions at all orders including
later contradictions. Withhold a complete rule when the criterion
fails. Never choose an order, representative or example using a
logical label.

The prior of locality and the order budget are supplied. The order
of a relation counts error mechanisms, not physical distance on a
lattice. This is motivated by the familiar connection between surface
codes and [homology](https://errorcorrectionzoo.org/c/surface). The
test asks whether it works directly on anonymous circuit columns with
no spatial embedding. The quotient need not work for every code or
every labeling of the same detectors. An arbitrary nonzero logical
functional cannot be deduced from detector data alone.

## Frozen independent population and isolation

Use the new populations defined in fixtures.py. These are independent
Stim circuit designs with a fixed noise recipe. Include rotated and
unrotated surface memories, repetition and color codes. Include a
small-distance stress stratum where locality may fail. No logical
outcome from any earlier study enters fitting or rule selection.
Strip all OBSERVABLE_INCLUDE instructions before forming the public
detector error model. No decomposition using a logical target.
Expose only anonymous singleton hit lists, no schedule, probability,
coordinates, detector order, original mechanism order, distance,
circuit type or target. Use only the learned observation operation
and these lists in construction. Freeze all predicted characters
and refusals in .holo before scoring.

During verification only, rebuild the complete circuit and match its
errors by detector signatures. Count missing or ambiguous alignments
as failures of complete recovery. Verify the independent ranks and
all short constraints, compare logical values on every basis element
of K and use the simulator to replay concrete pairs. Agreement on
a basis covers the full family under linearity. Score exact coverage,
incorrect releases and abstentions separately. Compare lower orders,
always equal, cardinality parity and the labelled exact reference.
Report cost including singleton interventions and candidate pairs.

Include two disjoint copies as an underdetermination control,
permutations as an invariance control and another labelling of
identical columns that violates the hypothesis. Verify that the
latter cannot be distinguished from public observations. Check
small abstract systems exhaustively, verify applicable statements
with Lean and FormalGen, and reproduce from a cold start.

Do not infer an unknown realized error from the predictor. No
claim of a new measurement channel, physical decoding accuracy
or independent invention of the supplied homology hypothesis.

carrier: catalytic_tape
geometry: linear functions on invisible changes modulo the span of short relations
tape-native loop: borrow bytes to transfer unresolved functions and reconstruction data, uncompute and verify the return digest
repro: python -B run.py check
hardware dependency: none
