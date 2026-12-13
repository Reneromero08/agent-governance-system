# Has the clock lost its origin or have the two sensors lost their common word?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset

Register before computing the results. The [parent](../blind_landing/README.md)
at `15159f83` can learn a connection if the two replies refer to one
word. Its independent-word control breaks the contract. Can the learner
notice and tell which part failed? Keep both candidate explanations and
allow abstention. This is calibration on an explicit family.

## Detect the change

Inherit the 44 alternating directed clocks, two known undirected
eleven-cycles A and B, a uniform eight-subset on 22 positions per trial,
independent sensor noise (hit probabilities 2/67 and 30/67), and cost
1/10000 per raw bit. Keep the clock fixed for a stream. The reference
lane uses named positions. The blind lane starts at an A position,
waits 0, 1 or 2 ticks and reads the hidden landing. Choose both before
seeing either reply. Start with the parent's same-word law. Consider
two persistent failures from a hidden block onward.

* R. Keep the common word. Add a fresh uniform offset over **all 22**
  positions to the blind lane, even at delay zero. Keep this offset
  through any further readings of this word.
* I. Give the blind lane an independent uniform eight-subset. It can
  keep its original launch.

Check whether any adaptive series of the old pairs can tell these
failures apart. Compare the information available from a same-position
query with every other old comparison at each fixed clock. Monitor the
zero-delay A0 self-comparison, 16 pairs per block, 128 blocks. Use
a uniform mixture of change likelihood ratios with first changed block
1 through 128, against no change. Stop at the first block boundary
with ratio at least 100. Count false alarms before the change,
detections, delay in pairs including the triggering block, misses,
unchanged false alarms and fees. Derive a finite-horizon false alarm
bound separately from the panel measurements.

## Diagnose with a new operation

Allow repeated readings on one fresh word per lane with the **same**
unknown offset throughout a trial. The blind reader moves by chosen
relative lags. The named reader can address any sites. Give no phase
or equality answers. Establish the minimum number of binary readings
for a population distinction, including adaptive protocols. Check
every cell for a blind two-tick edge paired with A0,A1. Verify overlap
counts by enumeration. Charge every repeat.

For affordable diagnosis use one named lap around A and one blind lap
at two-tick spacing, eleven sites each. Take r readings per site and mark
it if at least t hit. Discard each lap's orientation and origin. Compare
the resulting two shapes under R and I. Derive exact joint laws and
compare their centered ranks with the laws retaining only the two counts.
Also permute the blind marks uniformly after reading under R. Check what
a diagnostic trained only on R and I does when agreement in count
survives but agreement in arrangement is broken. This stress test is
outside the two-model guarantee.

Search r from 1 through 12 and t from 1 through r for each of shapes and
counts. Maximize minus log of the sum of square roots of corresponding
R and I cell products, divided by 22r. Use population probabilities,
float64 rounded to twelve decimals for selection and ascending (r,t)
to break ties. Rebuild selected laws using integers, bound their
equal-prior fixed-budget classification errors by affinity and check
the selected rates. Compare the selected shape detector, counts on its
same readings, independently optimized counts and shapes at r=t=1.
At most floor(480/r) fresh lap pairs each. Stop at the first R/I
likelihood ratio at least 100 or at most 1/100. Keep undecided paths.
Bound each wrong decision under the opposite model. Report diagnostic
behavior separately and composed with the alarm. No rearming.
Compute expected Brier improvement for a new blind shape given a new
named shape on the selected sensor. Transmit the R conditional law
only for an R decision, else use the marginal. Compare with a forecast
that uses only the named count. Separate predictive loss and read fees.

## Freeze before pricing

Use eight panels of all 44 clocks, permuted within panel. NumPy
default_rng seeds start with 792360 for monitoring and 792361 for
diagnosis, followed by panel and slot. Use separate streams for clock
permutations, tape and shuffling. Sample the true first changed block
uniformly from 17 through 64 inclusive. Couple the old pair observations
across R and I, with a common unchanged prefix and an unchanged control.
Use a new independent diagnostic stream on every slot to measure
standalone performance. In the composite score start diagnosis only after
a timely alarm. A premature stop is a failure even if a later diagnosis
would fit. Charge stopped prefixes only. Report standalone paths as
paired observations. No fitting or policy tuning on these panels.

Lock the law selections, decisions, stopping times and hashes of paid
paths in Git before joining with the labels for scoring. Verify the
finite algebra in Lean through FormalGen where feasible. Keep the
simulation, statistical guarantees and algebraic certificates distinct.
No claim of robustness to general drift or of a universal role for phase.

## Next step

carrier: catalytic_tape
geometry: cyclic words and their classes under rotations and reflections
tape-native loop: borrow, shift by pi, extract paid readings, reverse and verify
repro: python3 -B run_origin.py check
hardware dependency: none
