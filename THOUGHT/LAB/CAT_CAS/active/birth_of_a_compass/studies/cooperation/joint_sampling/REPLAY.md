# Learn a packet of four trials that cannot miss a defect

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns

This follow-up is motivated by the first [outcomes](results.json).
The first policy found just one true upgrade. On a low action,
four independent successes occur with probability 81/256. Inspecting
the archived loss pairs showed differences of 3 or 7 under bitwise
XOR. We now allow control of the dependence between random paths.
This is an additional instrument. Keep the original results intact.

## Fixed before the new evaluation

Use all 70 supports, 64 fresh replicates each, seed 6200000000.
Keep the same eight signed panels and the 72-packet budget. Draw a
new hidden panel uniformly from the four at every reset. Each action
on it has an independent uniform three-bit starting word. The reader
can add a command by XOR in a private chart. The experiment applies
an unknown invertible binary linear transformation to the command,
then adds the starting word. Each individual path is still uniform.
The attainable set of eight paths is unchanged.

Four commands cost one packet. For each command the reader sees a
success or failure. It may buy a second packet on the same action
and starting word. The reader receives the general fact that there
are at most two possible nonzero XOR differences between losses,
with the directions unknown. This follows from the two balanced
first splits. It receives no target counts, chart, panels or labels.
Record whether it ever obtains enough evidence to compress a sweep.

Begin by covering all eight words on an action with two packets.
When exactly two trials fail, save their command difference. Once
two distinct differences have appeared, search four-command sets
in lexical order for one that hits every translate of either pair.
Use it for all subsequent actions. If two failures ever appear in
a compressed packet, flag the assumption violation. Report both
unguarded answers and a guarded policy that withholds on detection.

Maintain all four-pattern supports compatible with previously
identified profiles. Stop when every remaining support makes the
same upgrade decision. Within each new panel choose the binary
question tree of minimum expected number of action tests needed to
determine its next state. Distinguish new unresolved profiles, merge
repeats, and merge outcomes leading to the same final answer. Use the
uniform support prior conditional on what has been identified.
Compute the tree before seeing this panel's replies. This minimizes
action tests for that transition. Calibration costs can vary.

Compare with a full eight-command sweep, a sweep skipping its second
packet after any failure, and a reader given the two directions for
free. Also compare with the original buyer on fresh independent
coins from the same panels. Count every packet spent on calibration.
Use the same decision rewards and paired bootstrap with seed 6300000000.
Report the costs and abstentions separately by useful and useless
upgrades. Success requires no mistaken decisions with stable wiring,
at least 90% correct on useful upgrades and a positive lower paired
endpoint against the independent buyer. Report the cost comparison
against the early sweep even if it loses.

Stress the instrument by redrawing the linear wiring at each panel.
The wiring stays fixed during that panel. Measure false confidence,
violations detected and incorrect decisions that get past the guard.
Separate this stress from the main test. Also check the simpler
intervention that replays one answer path across two questions on
the original two families. A change in the input relationships can
carry information even when one-action success probabilities do not.

## Next step

carrier: catalytic_tape
geometry: compatible supports, differences of losing paths and translated hitting sets
tape-native loop: borrow a starting word, compare, undo, change the command, verify
repro: python3 -B run_sampling.py check
hardware dependency: none
