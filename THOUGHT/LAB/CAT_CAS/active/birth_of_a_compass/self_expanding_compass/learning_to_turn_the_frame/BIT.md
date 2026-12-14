# Can one bit of calibration carry the useful distinction?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations

Follow up the [wiring study](WIRING.md). Its full reference
response worked on all trials and retained ambiguity. For the
same three-cycle I inspected the six possible first-port readings
of the independent reference after swapping the last two ports.
Their magnitudes 2, 4 and 1 distinguish the three cyclic shifts.
This motivates a narrower test on the same population. It is
exploratory, with no new training or independent sample.

Allow one equality comparator on the reference. A query chooses
a port number k and returns only whether the absolute reading
equals k. Keep the swap fixed and charge its reversal. Choose
the comparator before the reference reading from the posterior
of the sample phase. Use the unchanged reader's rule for
pricing future questions on the two possible sign decisions.
The known promise is a catalogue of simulated outcomes for
every remaining hypothesis, with no access to the hidden index.
Score at most one binary reference response on each of the same
2,304 trials. Do not identify a correct answer by majority.

Compare against **every** binary function on the six possible
wirings chosen before seeing the sample. This includes all
fixed binary decoders of a known reference, regardless of which
word was applied. Even give the fixed control the complete
observational class of the sample. Retain the exact remaining
family in each case. Include a reference moving with the wiring.
Keep the earlier authenticated sample plan unchanged.

Prediction. The sample divides into two types of class.
When the first three relative signs agree no calibration is
needed. Otherwise exactly one of the three cyclic positions
puts equal signs in the first two slots. An adaptive equality
test should settle every case. No preselected single bit can
encode all three possible distinctions. Check the conjectured
fixed ceiling of 1,536/2,304 by complete enumeration.

carrier: catalytic_tape
geometry: equal replies under reversible interventions and their surviving families
tape-native loop: borrow a nonzero region, perturb through XOR, recover the instruction and reverse the transfer with SHA-256 restoration
repro: python -B run.py check
hardware dependency: none
