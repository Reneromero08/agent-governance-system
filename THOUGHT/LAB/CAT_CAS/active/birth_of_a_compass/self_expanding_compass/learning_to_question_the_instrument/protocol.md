# Reader 64 | Can the Compass distinguish the world from its own instrument?

FRAME: bridge
CONSTRUCTION INPUTS: synthetic question histories, inherited probe law, legal deck, unresolved worlds and unknown instrument order
VERIFICATION INPUTS: complete counterfactual trees, alternate frames, replays, costs, negative controls and rollback
CARRIER: catalytic_tape
REPRO: python -B run64.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a way to disambiguate a change in evidence from a change in observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated phase probes of bit triples with shared angle and fixed but unknown pulse ordering

## What is being tested

[Reader 63](../learning_to_choose_instruments/REPORT.md) silently named
the opposite map when its timing pulse moved outside a reflection.
It also bought an instrument with fewer possible answers than worlds.
Test joint identification and a learned upper bound. Count every
refusal. A solution must work on the entire public family W, with
each legal ordered triple used at most once up to reordering per path.

The exact sensor returns a unit complex number at a common unknown
rotation and reflection. Before that frame is applied the position in
sixteenths of a turn is 4 times an integer weighted sum of three bits,
plus h on the first reading only. The setting h is either +1 or -1
and fixed for a run. It records the effective pulse polarity relative
to the data. Two physical orderings can have the same effective
polarity. Without reflection they coincide. The claims concern this
effective setting. No claim of identifying the physical cause follows.

Supply a menu of four times the site count unless deliberately thinned.
The first observation uses the inherited weights (1,1,2). No measurement
is free. A planned contact sees neither the true world nor a true frame.
All contingent questions are planned from W, predicted responses and
the legal menu. The planner can try three alternatives per node.
A failed plan buys nothing. The proof of failure may be only a search
failure, so distinguish it from capacity and full-table aliases.

## Already seen

The school reads only the inherited instrument and constructs all bit
words on five and six sites with 32 synthetic menus. It tries retaining
the probe or mutating one coefficient. It counts conflicts under both
pulse polarities and tests each edit against them. It selected (2,1,2)
in a four-way tie. Ignoring the second polarity gave the same edit by
tie order. On disjoint triples of length one through four it searches
361 small integer recurrences. It selected coefficients (6,-8) for all
three capacity sequences. Attest before pruning, including tiny adaptive
allocations, larger counts, four mutations and rollback.

Program byte 29 on the inherited image encodes the edit and recurrence
in a supplied instruction set. Seeds, symbol interpretation, scratch
planner and alternatives remain external. Cold reload every time.
The original 384-map presentation with no opening is development.
A pilot solved every map together with the setting using six contacts.
Both fixed schedules worked as well. The pilot, learned code and
count checks informed development. No fresh trial informed the freeze.

## Frozen tests

Use cases64.py and run64.py as committed. Present the full signed
permutation groups on four, five and six ports through sign bits at an
all-positive input and one input for each of the first n-1 flips.
Use twelve, three and one fresh menus respectively. The groups contain
384, 3,840 and 46,080 maps. Limits of six, eight and ten contacts
are the minimum counts permitted by the predicted joint capacities.
A presentation is a fresh site permutation and a new question menu.
Repeated presentations are not independent groups. No opening.

Use equality bits from the 203 partitions in checking_the_instrument.
Four presentations include the zero word. It allows no polarity
diagnosis. Also test the 202 nonzero members at six contacts. Generate
24 new sparse networks at each of 20 and 21 sites using the inherited
topology generator, 11 public signs, at most six changes, six planted
and 24 further banned questions. Give five contacts. Also reuse each
family at four, and at five with every question touching a selected
difference withheld. Keep all stress tests separate.

For the primary score, require the correct world and polarity at **every**
leaf. Test both polarities across both common reflections. The two
learned objectives also face alternating errors starting at plus and
minus 0.45 tick. Verify without using the planner's symbol table.
Count the world-only policy separately and record when it also identifies
the setting. Succeed at four ports only on all twelve presentations with
no wrong answers and no calibration bit. Call scaling to each larger
group successful only on every presentation of that group. Report the
sparse and partition panels regardless. Require rejection on all
impossible menus. Never change a failed trial after grading.

Compare with constant gains, an independent polarity bit with unchanged
phase budget and one extra bit charged, a stale version of that bit,
one edit on the second contact, the edit on every later contact,
the base plus (1,1,1), all 27 mixtures after the anchor, greedy width one,
and unchanged capacity pricing as if polarity had been given. Reverse
world order and shuffle question order for a separate transfer check.
The largest panel uses learned joint and world-only, independent bit,
constant gains and the single second-contact edit. Blind panels retain
both learned objectives, constant and all 27. The comparison against
a fixed schedule requires strictly more successes within a panel.
A tie is a tie. Report actual use of gain, sites, reference bits, planning
costs, refused families, carrier edits and verifier work.

Replay with the repository Python via `python -B run64.py check`.
Commit the program and protocol before generating fresh panels.
Store seeds, hashes for each complete tree and every refusal, work
and coverage. Recompute trees on replay. Never train on a stored plan.

carrier: catalytic_tape
geometry: partition pairs of world and instrument while preserving every compatible explanation
tape-native loop: reload the reader, change its instruction, run paired experiments, reverse the change and compare bytes
repro: python -B run64.py check
hardware dependency: none
