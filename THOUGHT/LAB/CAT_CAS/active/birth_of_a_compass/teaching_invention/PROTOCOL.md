# Can a teacher transmit an instrument-building procedure?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 teaching instrument discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Internal registration before calibration

The [previous relay](../instrument_invention/README.md) supplied the same
two-symbol pattern to both recipients. Here give the teacher small devices,
freeze one message, then open larger devices with new response tables,
ports, buttons, preparations and token dictionaries. No student sees any
other device. The test asks whether a learned rule helps within a shared
language and fixed budget. The experiment designer knows a solution based
on repeated binary differences. Include a strong independent solver.

## Circuit and interface

Use four data bits and a dirty cyclic register of width p. Each of three
shuffled buttons is reversible. Advance moves the cursor one position if
a source bit is set. Read toggles another data bit by the unknown binary
table f at the cursor. Fill flips a third bit unconditionally. The fourth
is unchanged. On matched sealed devices advance by the XOR of the source
and fourth bits. Opposite data with common cursor must have identical old
readings after every single button. Sealed operations must commute with
reversal of all four data bits, leaving the cursor fixed.

The learner gets p, the button IDs, and the original opaque pair-product
tokens on ten anonymous distinct preparations sampled without replacement.
Measure each single once. Identify advance by a failed loan return, read
by variation across repeats, fill by elimination. A test returns only one
aggregate loan-return flag and a set of possible after tokens per row over
all p starting cursors. No state IDs, cursor labels, truth tables, rank,
answer labels or cross-device button alignment enter the learner.

A candidate is a nonempty even mask of p ticks. For each tick, press
read on a mark or fill on a blank, then advance. The mask determines
exactly 2p presses. This clocked interface and the mask language are
given. Both the cursor and the fill bit must already be back at sampling.
Reverse every program physically after sampling and verify all bytes
and hashes. Reuse the prior four-phase tape for every distinct old token
measurement. Charge repeats even for shared cached responses.

Classify an outcome as variable, unchanged, or a stable split of all ten
joint signatures. Freeze the first split. Require 16/16 joint signatures,
data independent of the cursor, and loan return at sampling on every
input. Record any other outcome or false selection. At p=16 and p=32
give every method exactly log2(p) mask trials plus the same three singles.
Pad after selection with full masks without changing the choice. Report
teacher, recipient and validation costs separately.

## What can be taught

For p=8 enumerate the 127 nonempty even masks on seven training devices.
Take the first table of each distinct cyclic rotation rank 2 through 8
in a random shuffle of integers 1..254 with seed 62008. Use independent
devices seeded 62080+i in encounter order. Rank is the dimension over
binary scalars of the span of all rotations of the table. Training
receives anonymous outcomes only.

An instruction chooses a lag 1..3, one of 16 Boolean functions of two
inputs, and one of two binary search orientations. Start with the first
tick marked. Update every bit simultaneously from itself and its cyclic
predecessor at the specified lag. Retain generations 1 through p-1. Use
truth table bit 2*current+predecessor. Disallow empty or odd generations.
Search the list at its middle, going later after variation when direction
is 1, earlier when 0, and oppositely after no change. The teacher tests
all 96 instructions offline on the observed table, maximizing devices
solved in three probes. Break ties by ascending lag, truth table, then
direction. Send only the winning seven-bit index 32*(lag-1)+2*table+direction.
An illegal expansion on a new device earns zero credit.

Compare against the following policies with identical local costs.

- No message, same language. Maximize distinct legal generations using
  syntax alone. Average credit exactly over all maximizers and directions.
- Active no-message variant. Use a first probe at the start of a maximal
  list to infer orientation, then bisect the remainder with one fewer
  trial. Average over the tied lists.
- Flip only the message direction. Separately repeat the previous
  alternating read and advance program across the ring, then try dense
  prefixes of lengths p/2, p/4 and so on down to 2.
- Supply a mathematical solver with the binary difference law. Generate
  each mask using binomial coefficients modulo two and use increasing
  difference order after variation. It receives no teacher message.

## Test sets and predictions

Hold out p=16 and p=32. At each width use eight independent tables per
rank 2..p and 64 additional uniform nonconstant tables. For each width
use seed 70000+1000*p+i in increasing rank then repetition order, followed
by the uniform rows. Use a separate stream offset by 1000000 to generate
the table. For rank h+1, duplicate a half-width table of height h when
h<p/2. Otherwise choose a uniform first half and XOR it with a half-width
table of height h-p/2 to get the second half. Height zero is all ones.
Independently verify ranks. Match sealed devices to one replicate per
rank at width 32. No adjusting the rule after opening either test set.

Predict complete teacher and algebraic recovery, with both exceeding
each other untaught benchmark on the balanced strata and no false
selection on sealed devices. Report uniform scores even on a reversal.
Check every response table at widths 8 and 16 independently of the
seeded evaluations. Report whether one fixed mask can serve all ranks,
and bound how many distinct ranks an adaptive depth-d search can cover
if every admissible probe splits at most one rank and has two possible
unsuccessful outcomes. Verify the key logic in Lean and use FormalGen
for evidence and exact replay. Limit claims to the supplied interface.

## Next step

carrier: catalytic_tape
geometry: antipodal classes and cyclic shifts of a hidden response
tape-native loop: borrow, advance, sense, reverse, restore, verify and choose
repro: python3 -B run.py --check
hardware dependency: none
