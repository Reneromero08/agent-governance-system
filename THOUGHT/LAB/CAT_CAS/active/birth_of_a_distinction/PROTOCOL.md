# The Birth of a Distinction | Experiment 1

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_distinction
CORE_TARGET: reusable reversible probes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer experiment with direct reversible access to the state

**Carrier:** catalytic_tape
**Geometry:** four positions per rotor in units of pi/2, plus one dirty cell
**Repro:** `python3 -B run.py --check` from this directory
**Hardware dependency:** none

## Question

Does keeping a successful experiment as an executable operation let an observer
learn further distinctions at lower cost? The three-rotor case is a known pilot.
The following five-rotor design and budgets were chosen before running the sweep.

## What the observer can do

Each rotor starts at +1 or -1 modulo 4. Only the cosine of the first rotor can
be sensed. The sole interaction with hidden rotors goes through a dirty cell.
The public moves add or subtract the dirty cell from the first rotor, add or
subtract the current hidden port from the dirty cell, or route hidden ports.
Each trial runs a word, samples once, then runs the inverse word. The verifier
compares bytes and SHA-256. An inverse failure aborts the experiment.

During search, the observer receives anonymous training rows with four repeats,
one per possible initial dirty value. It must reject every dirty-dependent
reading. A retained word must split a previously indistinguishable class.
The observer never sees a target, rotor coordinates, gate semantics, verification
digests or test panel. Its memory of a distinction consists of the executable
word and its training readings. Probes run from scratch on new rows.

## Comparisons

For the original three rotors, use the first three lexicographic preparations
from {1,3}^3 for discovery. Repeat the original length-three search, followed
by length-two composition with the learned word. Score hidden equality on the
other five states with all 16 independent dirty-value pairs. Check reversed
order, disabled coupling, global reflection, and the entire linear single-read
family. This pilot has reflected duplicates. The larger trial separates orbits.

For five rotors, run 24 paired worlds, seeds 0 through 23. Randomize the six
command names, two signed routing permutations and teaching rows. Require that
every hidden port can reach the coupling. Partition the 16 global-reflection
pairs into nine training pairs (one random member each) and seven test pairs
(both members). Nine distinct binary signatures require at least four
binary distinctions. Freeze all probes before fitting any output rule.

All policies start empty. Each continues the same breadth-first enumeration
of primitive words up to length six. Priority experiments run first. Charge
duplicates again. Stop when training rows separate or the budget runs out.

- Flat keeps its measured distinctions without reusing them as commands.
- Sham extends a random word of the same length at each discovery.
- First extends the first discovery with arbitrary primitive strings on either
  side in increasing length order. It can keep later observations.
- Recursive extends every new discovery by one primitive on either side.
  Successful extensions can themselves become new operations.

A credit pays for one forward or inverse primitive, one sensor call, one byte
comparison of the whole register, one SHA-256 call, or one byte of proposed or
stored program data, including a one-byte length and stored one-byte readings.
The program and readings budget is 128 retained bytes per policy. The dirty cell
is one byte. Report proposals, reads, expanded work and stored bytes separately.
The model excludes simulator setup, host object overhead, bookkeeping, loop
control and scoring. Verification replays after freezing are outside search.
No inference about physical energy, wall time or complexity classes follows.

Primary endpoint at 65,536 credits: count worlds with exactly the 16 reflection
classes across the full state space and perfect prediction of all ten pairwise
equalities on unseen orbits. Use affine binary rules fitted only on the nine
training rows after discovery. Also show 4,096, 16,384 and 262,144 credits.
Report wins, ties and losses at the primary endpoint. A benefit over flat
alone cannot establish a benefit from recursive reuse over first-only reuse.

## Transfer test

Pair each source with a fresh world (seed + 1000). Compare a fresh recursive
observer with one that imports only the source's frozen programs, pays to load
and retest them, and then runs the same search. Give both policies the same
source training bill. Repeat with the original command names and with a fresh
random remapping. Report completion and paired work including the common source.
Success on rewired ports alone leaves dependence on the instruction interface open.

## Next step

carrier: catalytic_tape
geometry: signed phase rotors and one borrowed register
tape-native loop: compose, sense, invert, compare, keep only validated distinctions
repro: python3 -B run.py --check
hardware dependency: none
