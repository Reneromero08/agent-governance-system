# Start selection on the 76 archived levels

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reliable242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test the cost of island recovery without selecting a winning start
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds

The original ring of 76 starts and two directions is development data.
The exploratory fit for this ring used one previous first-site scalar
per level to plan, and the closest midpoint triple first when several
disputes appeared together. Keep the first two requested IDs fixed.
No change to sites, roles, width, thresholds, exact intermediate
partitions, final gas replay or the 76 levels.

## Comparisons fixed before running the controls

1. Repeat the 152 original cases with the frozen component-size feedback
   rule, with and without midpoint priority. Run the learned schedule
   with and without priority. Count every start and direction.
2. Randomize names independently within each role once per case using
   a single Python Random(242) stream, sampling the old then new list in
   full, forward starts 0 to 75 followed by reverse starts 0 to 75.
   Compare feedback plus priority, stale scheduling information plus
   priority and correctly remapped information plus priority. Match
   the first two IDs across all three arms. This tests identity reliance.
3. Force all 76 times 75 distinct ordered first pairs, then use the
   forward ring after the second, skipping the first. Use the learned
   schedule and midpoint priority. The planner may reorder only the
   remaining IDs. A region with no permitted order falls back to its
   requested order. Keep every fallback, report all misses and check
   whether any first pairs force additional samples.
4. Verify the obstruction for anonymized rows. A pair of independent
   uniform queues, one per role, is equivalent to random assignment
   within each role when hidden labels have no predictive metadata.
   Verify the competing earlier and later triple deadlines using
   integer witnesses and count their order conflict exactly.

## Accounting

Plan from one paid first site per row, never from a later site, a
winning order, a final component label or a score. In the planned
arm, build the order backwards within each region using the first
feasible deletion in reverse request order, with backtracking. Avoid
exposing uncertain links internal to a sure component before there
is a sure path. Where several ambiguous bridges interact, require
shorter overlapping bridges first or simultaneously and sure paths
for same-component pairs in exposed bridges. Split regions with
only one bridge along their sure components. Resolve simultaneous
live disputes by smallest midpoint span. All decisions on membership
use current readings. No future live row is available.

Report the 76 calibration readings separately and also added to the
price of a first deployment. The strict cold arm has no calibration.
The previous archive supplied the data for fitting the rules. These
controls test robustness to orders and names on the same archive.
They cannot establish generalization to independent forms.
