# Can the Compass recover a useful clock from the order of experience?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_hidden.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a clock and translate an action from ordered observations alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite periodic emissions on privately relabeled three-action cubes

Freeze before enumeration or scoring. Build on [phase confidence](../phase_confidence/README.md)
at `874eaa20`. Reuse its 240 second-panel game messages, policies,
tasks, offers and true translations. These packets are known. Use new
calibration data and no sensor tags. Carry the family of all maps
that pass the earlier within-group test. Only a nonempty unanimous
family may authorize an answer. Calibration cost is additional.

## Generator

Use seed 792315. Randomly assign 80 cases each to periods 11, 22
and 33, independently of the game. Draw a uniform binary word of that
length with high fraction 4/11, rejecting words with shorter period.
Draw a uniform initial position. Advance one position per reading.
Each round presents a fresh uniform first token u. Pay for partner v,
a different symbol. On a high position weight each of the four
neighbors by 15 and each of the other seven by 1. On a low position
use 1 and 9. All rows sum to 67.

Only ordered pairs (u,v) reach the predictor. It may count arrivals.
Supply no phase, timestamps, period list, map, hidden mode, labels
or game information to the clock fit. The receiver knows the
previous sensor's two response patterns, trusted anchors, star and
cube model. The task-specific columns can enter the separate decision
filter only. Compare four 192-probe schedules.

* Forward follows the generated sequence.
* Reverse reverses the entire sequence of pairs, including the test
  block. Score against the correspondingly reversed hidden program.
* Shuffled applies an independent random permutation to the same
  complete pairs. Keep the exact multiset. Do not assume this
  without-replacement control is identical to independent sampling.
* Independent replaces the hidden position with an independent fresh
  uniform one each round, sharing first tokens and sampling tickets.
  This is the exact uninformative control.

## Fit once, forecast blind

Fit jointly on the first 96 pairs. Test every integer period 1
through 40. At each period admit every binary word, with no duty-cycle
restriction. For each translation and position, count hits h and
misses m. Choose high if 16h exceeds 13m and low otherwise. Maximize
the sum of those winning scores minus four times the period. These
integer scores approximate log likelihood in quarter bits with a
one-bit cost per stored position. Break ties by smallest period,
then lowest map index. This is a prediction rule, never a certificate.

Freeze the inferred translation and repeating word. Predict the
next 96 partners using only the first tokens and arrival numbers.
Measure log gain in bits over the uniform forecast. Score recovery
of the fundamental period, full binary program aligned to arrival
zero, predicted future modes and chart using the hidden keys only
in evaluation. Report exact and mistaken actions, missing releases,
time and action before full recovery. Compare outcomes on all cases
and the 177 initially disputed transfers. Report by period.

Use the previous 1% per-run bound for a single evidence account
starting after the training block. Keep all dictionaries at that
point, including poor training fits. For each test reply and
candidate map, multiply by the predicted weight of the reply divided
by the mean predicted weight within that map's group. Use the prior
conservative log grid and exclusion threshold. Release a move, a
game forecast and a translation separately as in the predecessor.
Record true exclusions and failures. The transfer criterion requires
both positive mean blind gain and more correct disputed moves in
forward than in shuffled and independent. Preserve negative results.

## Exact information in time

For independent hidden positions verify that every ordered record
has the same likelihood under every dictionary. For a uniform
initial position on a fixed cycle, calculate the probability that
two observations coincide as a function of lag. Ask whether its
first positive maximum identifies the period and whether the full
two-reading law then identifies incidence.

Consider the harder question of recovering the hidden program up
to rotation from exact laws. Exhaust all primitive words of lengths
11 and 22 at the stated density. At each order compare all lag
patterns together, including the lower orders. Find the smallest
order that separates every rotation class. Search through four,
continuing on unresolved groups as needed. Separate time reversal
from other ambiguities. Report explicit equal-law pairs and a
distinguishing statistic whenever possible. Treat this as an
identifiability calculation with exact distributions, separate from
the finite training comparison. Do not extrapolate to all periods.

## Next step

carrier: catalytic_tape
geometry: an unknown cyclic binary word and a family of 151200 incidence maps
tape-native loop: borrow, disturb by pi shifts, extract paid pairs, undo and verify
repro: python3 -B run_hidden.py check
hardware dependency: none
