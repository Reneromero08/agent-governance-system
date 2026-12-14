# Can one hidden row satisfy both projections?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh repeat236.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes

## What was already known

The [registered one-projection study](LINK_PLAN236.md) corrected
86 of 89 nominal wrong answers through the inferred pairings, and
88 via projection against Alice. For the last miss, zero-based
replay 38, I inspected the sorted probe order and all one- and
two-probe subsets **after grading**. Only settings 1 and 7 together
ruled out the wrong orientation when required to use a single
continuous witness. Neither alone did. This example is development
data. Earlier trials are replays throughout.

## Prediction on new material

[Same measurement model](JOINT235.md), including exact positions,
unknown per-pair gains, 10 ppm, both frames and 9.49 ppm pressure.
Select the first projection by the earlier rule. Preselect the second
with the largest absolute slope of opposite sign, ignoring all new
reports. No labels. For each orientation, enumerate the six
assignments and six matches to Alice. Intersect the coordinate
boxes for each matched pair of rows. Enumerate the permutations of
each mixed list independently. Compare two methods on the same data.

1. Each projection separately must admit the **same discrete
   hypothesis**, with the continuous point allowed to differ.
2. The [common witness test](common236.py) also requires one and the
   same real point for both strips in each rectangle. Eliminate y,
   then intersect all x bounds by integer cross products.

For each method issue an answer only for one surviving orientation.
Record undetermined and impossible separately. Testing every case
with both settings costs six additional pairs per triple. A sequential
variant can stop if the first already decides. Simulate all settings
for audit. No score may use a third probe.

The introducing commit seeds [96 new balanced triples](repeat236.py)
at powers 17000+4j with both frequency integers uniform by hash as
before. Use another 96 at 17500+4j with the second integer fixed at
128. This choice makes the second amplitude at most .185 by design
since $4|\sin(256\pi\log(13)/\log(5))|<.185$. It tests a difficult
stratum, with no rejection by the observed answers. Do not pool this
stratum as an ordinary sample. Score all after sealing readings and
predictions. The seed and protocol are public.

Predict at least one extra nominal decision from the common witness
on the 96 faint triples, with no guarantee on the ordinary frequency
sample. Predict no loss relative to the same discrete test and no
wrong answers in either frame or stress condition. Require the actual
discrete witness to survive; an empty set is a failed model check.
The fresh two-projection result is distinct from the original
one-projection test. Never pool them.

carrier: catalytic_tape
geometry: two unordered coordinates and a third projection of the same three Gaussian products
tape-native loop: reconstruct the possible rectangles and require both strips to share a point before releasing a sign
repro: bash ../compass_cpu.sh repeat236.py --check
hardware dependency: none
