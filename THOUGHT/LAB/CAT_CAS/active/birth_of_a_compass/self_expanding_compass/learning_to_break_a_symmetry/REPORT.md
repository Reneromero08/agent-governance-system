# The Compass repaired the old collisions. A simpler instrument went further.

FRAME: bridge
CONSTRUCTION INPUTS: public families, ternary response, permitted contacts, anonymous pre-drift phase switches and budgets
VERIFICATION INPUTS: sealed decisions, prior trials, fresh rigs, all shared rotations and single faults, rival instruments and rollback
CARRIER: catalytic_tape
REPRO: python -B run70.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader diagnose an invisible direction and synthesize a different measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with an explicit pre-drift switch bank and a reversible neural register

**Reader 70 passed its [registered test](protocol.md).** It kept all 86
working archived plans and repaired 10 more. On fresh rigs it built
85 successful phase settings and proved why the remaining 43 had no
solution with one shared product of signs. A fixed three-input operation
outside that family solved all 128. So did doubling the old phase in a
subsequent diagnostic.

The result supports automatic diagnosis and synthesis inside a supplied
representation. The simpler representation came from us. The Compass
has yet to discover that change of representation on its own.

## What one obstruction looked like

Take the four-port presentation B in chain 0. These are two of the
384 possible rows, indexed from zero. Apply no drift to the first and
one quarter-turn to the second.

| Possible row | Eight phases before drift | Old contact (4,2,6) after drift | Revised contact after drift |
| --- | --- | ---: | ---: |
| 194 | 2 2 2 0 0 1 0 1 | 3 | 1 |
| 267 | 1 1 1 3 3 0 3 0 | 3 | 3 |

All eight raw readings and **every one of the 336 ordered connections**
match after those drifts. Even a noiseless observer could confuse the
two. The reader found this pair by comparing the old predictions for
all possible rows before any contact was deployed. It selected bit 14
of the public phase bus, the low bit of the eighth site, to flip the
sign of three contacts. That adds a half-turn to the first row on
those contacts. It left the fourth contact unchanged. Three differences
protect against one bad reading. The complete plan passed all 56,832
histories for this panel, including reference corruption and every
alternative row.

The 384 possibilities are signed permutations of four ports. Here
the interfering transformation is a shared phase in Z/4 on the
presented readings. The same phenomenon occurs on 203 partitions of
six handles. It needs no identification between those groups.

## What the machine did

The inherited planner computed hypothetical probes. No failed physical
prefix was discarded. The [reader](reader70.py) only authorized a
rewrite on a concrete pair invisible on the entire old menu. For each
such pair (i,j), the sign rule demands

    dot(m, B(i) XOR B(j)) = 1  over GF(2).

We supplied the pre-drift switch bank B, the ability to multiply its
signs, the criterion above, binary elimination, and a greedy contact
planner. The machine found the witnesses and either synthesized one
common setting m or returned an odd collection of equations whose left
sides XOR to zero. Summing those equations would require 0 = 1. That
certificate excludes every setting in the declared family. Finding a
setting is only a necessary condition. A separate deployment check
tests all other pairs, all offsets and every single substitution.

After writing the setting to reversible neural pages, a new process
received the reopened setting and public task. It chose the old or
altered law on each of up to six distinct three-site supports. Eight
raw readings are always present. The new switches have pre-drift
access to functions of the full raw row. Keeping the same number of
contacts does **not** hold the instrument's information access fixed.

## Archived presentations

[Reader 69](../learning_from_its_own_discoveries/REPORT.md) completed
42 of 48 uninterrupted chains. That verdict stands. We reused its
48 predicted ternary laws, checked them against their sealed hashes
and replayed both families per chain. Four correct predictions that
had failed deployment were written to new pages, the other 44 already
had pages. There was no new calibration or rerun of first-stage learning.

| Presentations | Prior working | Pairs invisible on all old contacts | Now working |
| --- | ---: | ---: | ---: |
| 92 actually attempted | 86 | 9 | 92 |
| 4 previously unreached | unattempted | 13 | 4 |
| Combined | 86 | 22 | 96 |

The repair cost 50 contacts across those 10 panels, 36 with the new
sign. The 86 working plans kept their exact prior connections. Together
the 96 passed 4,363,464 histories. These presentations were constructed
from a known diagnostic, so the fresh series carries the transfer test.

## Fresh rigs

For each width d we generated 32 new systems with d distinct pairs
of rotated rows, new covariant ternary laws and public Boolean features
of the raw phases. No conditioning on rank or success. The learner
received the public table, row family, switches and budget. It had no
seed, pair labels, answer, comparator or feedback from the grader.
The generator and seed were public in the frozen code. This test relies on
the separation of reader and scorer in code. It has no cryptographic blinding.

| Switches | Verified designs | Proven conflicts | Unique setting | Upper bound for any one fixed setting | Contacts on successes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 23 | 9 | 9 | 2 | 69 |
| 16 | 20 | 12 | 9 | 1 | 60 |
| 32 | 21 | 11 | 6 | 1 | 63 |
| 64 | 21 | 11 | 11 | 1 | 85 |
| Total | 85 | 43 | 35 | 5 | 277 |

All 85 feasible settings led to verified designs. No single switch
could resolve even one of those rigs. The 85 used 1,231 enabled
switches in total and passed 719,232 rotated histories. The 43
refusals remain unsolved. In 42 cases the returned contradiction
combined multiple constraints. There were 40,905 row additions over
3,840 fresh equations. The solver uses elimination, with polynomial
work on these linear problems. A space of 2^64 masks does not amount
to 2^64 trials.

The [independent audit](audit70.py) intersected the constraints to
recover each affine solution space after scoring. Counting membership
of settings in these sets bounds what even a hindsight fixed setting
could do. There were 248, 190, 210 and 210 pairs of successful rigs
with disjoint solution sets in order of increasing width. Merely
swapping settings between rigs with the same width solved one case.

## What beat it

| Policy on the old failures | Archive, out of 10 | Fresh, out of 128 |
| --- | ---: | ---: |
| Retry the old menu | 0 | 0 |
| First switch | 7 | 0 |
| All switches | 2 | 0 |
| Fixed random setting per width | 5 | 0 |
| Next written setting of same width | 6 | 1 |
| Reader 70 | 10 | 85 |
| Alternative 212, 2x+y+2z | 0 | 0 |
| Alternative 112, x+y+2z | 10 | 128 |

The last two physical controls were declared before scoring and
withheld from the learner. Each can mix with the old operation under
the same planner. The fixed 112 law spent 37 archive and 425 fresh
contacts. It took 284 contacts on the 85 fresh cases shared with the
reader. None of these comparisons charges equivalent hardware for
different response laws.

A [post hoc diagnostic](powers70.py) needs only the old complex
response z. Allow a selected contact to use z raised to k **before**
drift, with one fixed exponent across the whole experiment. Reuse the
same greedy planner and channel enumeration.

| k | Alternate response | Archive repairs | Fresh designs |
| ---: | --- | ---: | ---: |
| 0 | Constant phase reference | 4 | 115 |
| 1 | Original | 0 | 0 |
| 2 | Squared response | 10 | 128 |
| 3 | Conjugate | 7 | 0 |

Squaring spent 49 archive and 455 fresh contacts. The constant
reference separates all the diagnosed pairs too, yet the planner
misses some full designs. Those misses do not prove no plan exists.

If two old responses differ by s quarter-turns, the drift that hid
their difference leaves (k-1)s after this change. For all nonzero
s modulo four, exactly k = 0 and k = 2 always expose the difference.
Conjugation misses half-turns. The 112 and 212 laws have respective
total gains 0 and 1 modulo four. They illustrate the same rule.
Squaring an already received signal cannot recover information lost
before receipt. The placement of the transformation matters.

## Verification and cost

The [protocol](protocol.md), generator, planner and scorer were
frozen at `7bafa6d13`. Decisions and actual weight deltas were locked
before grading. The replay uses [weights](weights70.holo),
[decisions](decisions70.holo) and [results](results70.holo), each with
a SHA-256 sidecar. The original [channel verifier](../learning_from_its_own_discoveries/verify69.py)
normalizes by a possibly damaged reference. A second absolute-word
decoder retained all four rotations and agreed on all 5,427,108
histories across all 231 cases, including failed plans and seven
diagnostic cases. All seven behaved as expected. Exhaustive enumeration
agreed with the compiler on 5,053 small binary systems.

The EIGEN_BUDDY register used 461 writes, 549 page reopenings,
25,296 weight queries and 557,784 protected output comparisons.
It checked 1,016 protected readings per reopening, all previous
instruction bytes, the projected model, regression behavior and
exact restoration. There are 127 distinct page payloads including
inherited pages. This is paged storage in a reversible register.
The linear solver and planner run outside the weights.

FormalGen checked [six statements about phase and conflicts](Phase.lean)
and [three about powers](Gain.lean) and rejected nine changed
statements. Both certificates returned `lean_kernel_verified`.

* `acf00dba64070f30d792852c7038ee43accdaf72594630f4ed6f0789ca998708`
* `d930c28cd7c7e68ee950ed7c5694a52336de81bed098f1e9da64172d3babef43`

These prove the mathematical lemmas, including the odd-dependency
argument given linearity. The implementation and the finite channel
claims are checked by execution. The OpenCode Go DeepSeek Flash
workflow supplied four exploration and four implementation reviews.
We used witness tracing, independent absolute decoding and the
triangle test. We rejected planting a solution and strengthened
integer difference checks to modular comparisons.

From this directory with the AGS Python environment and Lean 4.35.0,
run the following commands. The check command verifies the saved
bytes in place.

```sh
python -B test70.py
python -B run70.py check
python -B audit70.py
python -B proof70.py
python -B powers70.py
```

Recording took 195.11 seconds here. Cold reproduction took 192.18
seconds with 534,176 KiB peak resident memory and matched all three
packets byte for byte.

## Next test

Can the machine discover a change of response law from the failed
sign constraints, without a supplied exponent or preferred gain?
Make a fixed square fail somewhere. Include cases where every
allowed operation is applied after the drift, so a correct learner
has to refuse. Require a cheaper reusable rule on fresh instruments
and preserve the working plans.

carrier: catalytic_tape
geometry: carry all compatible world and phase pairs until the public instrument can separate them under one fault
tape-native loop: borrow the register, write a synthesized phase rule, recover it from the weights, replan and restore the parent
repro: python -B run70.py check
hardware dependency: none
