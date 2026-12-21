# A wrong prediction can build the instrument that corrects it

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_echo.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-generated tests and representation growth from complex returns
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear software experiments with exact complex observations

Research-Gate: diagnostic exact linear identifiability and boundary counterexamples

**On an engineered path the learner made 15 successive, necessary
expansions.** It generated a shortest 30-action experiment that
distinguishes a 16-position path from one ending a step earlier.
On 24 dense devices the longest strict chain was one. All 36 device
models predicted every finite continuation, and their measurements
recovered a new mixture in every case. A hidden cycle outside the
assumptions defeated the stopping rule.

The previous [detector study](cover.md) learned a rule for collisions
of discrete signals. Here a single reading can carry phase and magnitude.
A discrepancy creates an additional coordinate in a linear representation.
The experiment language and depth unit changed, so the earlier
[13-link result](gap.md) is not a matched baseline.

[Persistent goal](GROWTH_TEST.md) · [Protocol](ECHO_TEST.md) f976cdb43 ·
[Learner](echo.py), [plant](echo_plant.py) and [grader](audit_echo.py)
ecb39c72c · [Raw ledger](echo_stream.jsonl) · [Counts](echo_receipt.json)

```sh
python3 -B audit_echo.py check
python3 -B echo_certificate.py check
```

## What happened on the path

One input moves a signal one position away, a second moves it back,
and the others do nothing. Leaving the path extinguishes the signal.
Only the source position is visible. The learner had no path, size,
direction labels or suggested experiment strings. It began with the
empty experiment and ten possible pairings of four actions.

On device E, after 14 expansions the existing tests predicted that
15 forward moves left no measurable signal. The learner generated
15 return moves. The resulting prediction was zero and the reading
was one. This was the 724th distinct query. The learner kept both the
new preparation and the new measurement, then completed verification
at 883 reads and 28,360 applications including restoration. The reversed
device T yielded the opposite word. Both retained two possible wirings.

A 15-position path and a 16-position path differ only after reaching
the extra position. Observing the difference requires returning to the
source. At least 15 moves in each direction are necessary. The independent
[pair search](echo_certificate.py) recovered precisely the learner's
word as a shortest separator at each of the six path sizes and orientations.
For paths of n and n-1 positions the minimum length is 2(n-1).
This is an observation bound. An agent already told the family could
write that word directly.

Every new measurement was tested on the residual left after predicting
from the existing basis. No shorter measurement saw that residual.
For each child with a learned parent the grader reran the learner
from the same incoming memory, forbidding the parent's detector and
all detectors proportional to it on the reachable space. The chain
counts only if no installed replacement saw the original child residual
and every earlier link also passed. These are dependencies within the
supplied search procedure. A blocked readout used as a detector may
still occur as part of a raw word for another purpose.

| Cases | Maximum rank | Strict links per case |
|---|---:|---:|
| 6 scalar | 1 | 0 |
| 24 dense | 7 | 1 |
| 2 paths of size 4 | 4 | 3 |
| 2 paths of size 8 | 8 | 7 |
| 2 paths of size 16 | 16 | 15 |

Across the dense devices, 18 discoveries required two actions to see.
Every one had a substitute after deleting its parent. A long experiment
and an indispensable sequence of discoveries measure different things.

## Why the measurement generator works

Let v be the unit source. A word p runs left to right and prepares
a vector x(p). Write h(p) for its complex inner product with v,
conjugate-linear in the first argument v. The only sensor returns h.
Every action has its adjoint among the actions under some fixed
involution for that device. The learner keeps all such pairings until
a measured word and its proposed reversed partner violate conjugacy.

For a true pairing let p* reverse p and substitute each partner.
Then h(pq*) is the inner product of x(q) with x(p). No numerical
dimension estimate is needed. Keep a square response matrix with
rows indexed by installed tests and columns by installed preparations.
It starts at [1]. For a new preparation p solve for coefficients c
that reproduce its readings on the installed tests. In the real device
the remaining error is

    z = x(p) - sum_i c_i x(p_i).

For every surviving pairing try the reversed partner of p and of
each p_i with nonzero c_i. Only scalar observations and arithmetic
are needed. If the predictions all hold, z is orthogonal to every
term in its own expansion under the true pairing. Its squared norm
is zero. If one prediction fails, the difference is the pivot obtained
by adding the new row and column to the response matrix. A nonzero
pivot preserves invertibility. The learner updates its inverse and
uses that extra coordinate in subsequent tests.

Thus the process cannot add more than the reachable dimension r.
Closing one-step extensions of each basis preparation then suffices
for all words by linearity. This argument uses finite dimension,
exact observations and the adjoint promise. It supplies no robustness
bound under noise. For m letters and H possible pairings, the scheduled
preparations come from at most 1+mr words. Every proposed measurement
is a paired reverse of one of these. Caching bounds distinct training
reads by H(1+mr)², with word length at most 2r. H itself can be large.

The verifier independently checked the physical images of every learned
basis state under each letter, the source, inverse response matrix and
observation functional. It also computed the span of every shorter
readout layer using the actual adjoints. All arithmetic used Gaussian
integers or rational complex coordinates. The verifier never supplied
the learner dimension, matrices, intermediate states or an error signal.

## The new capability and its cost

After learning, the verifier supplied a fresh mixture through the same
sensor port. The learner used its installed tests and inverse response
matrix to reconstruct coordinates. All 36 recovered the physical
mixture exactly. Hence all their future responses agree by the checked
action equations. A rank-r basis needs r scalar readings for this
calibration. Any scheme promising exact reconstruction of an arbitrary
reachable mixture needs at least r, even adaptively. Along a shorter
transcript there is a nonzero vector in the common nullspace of its
tests. Adding it preserves every answer and the adaptive path.
The finite census checks one deterministic mixture per case. The
lower bound concerns arbitrary mixtures.

| Arm | Certified | Training reads | Applications with undo | Charged arithmetic terms |
|---|---:|---:|---:|---:|
| Persistent | 36 | 5482 | 85640 | 20611 |
| Erase prior pairings | 36 | 5506 | 85784 | 20704 |
| Trusted pairing | 36 | 5308 | 82480 | 20449 |
| All one-step test extensions | 36 | 16264 | 255576 | 63127 |
| Rank limited to two | 6 | 421 | 1380 | 353 |
| All words through length two | observation only | 756 | 2592 | 0 |

The last two arms leave tasks unfinished. Arithmetic terms count
nonzero products in the learner's dot products and inverse outer products.
They exclude divisions, bit complexity, instrument execution and grading.
Live spent 42,820 query letters (one byte each), 5,246 pairing comparisons
and 3,990 proposed tests before cache filtering. Mixture calibration adds
194 reads and 868 actions per full arm. The 56 separate deletion reruns
cost 10,294 reads and 180,600 actions and all stayed open. Complete
replay including controls and verification used 4.45 seconds elapsed,
4.45 CPU seconds and approximately 22 MiB peak process RSS. These are descriptive
costs for one exact census. No timing or cost promotion.

Memory changed 11 transcript digests and only two read counts.
The three recurring devices each narrowed from ten possible pairings
to two and then one. Removing memory preserved correctness. The main
capability came from generating new tests within an episode.
Across devices the retained knowledge is the set of surviving pairings.
The representation is rebuilt per episode.

## Two different failures

* With scalar actions i and minus i, conjugating the system leaves
  every magnitude unchanged. One complex reading distinguishes the
  signs. The return phase can carry information invisible to magnitude.
* A seven-position directed ring with all four actions moving forward
  violates the adjoint promise. Every measured answer agreed with a
  device whose actions all send the signal to zero. Both were declared
  closed at rank one after 21 readings. Seven forward actions return
  one on the ring and zero on the other. For any finite maximum measurement
  length, a longer ring repeats this obstruction. The promise cannot
  be verified by merely observing a longer finite streak of zeros.

We supplied the linear representation family, exact arithmetic,
possible adjoint relation, extension rule, residual test and inverse
update. The learner chose the actual experiments, rejected explanations,
determined when its current representation was inadequate, added
directions and used them to build the next tests. It did not invent
linear algebra, change the search language itself or discover a way to
certify the physical promise. The next unresolved issue is what
observable evidence could replace a trusted adjoint alphabet.

Checked the board and local commits. OpenCode Go stopped before dispatch
because this automatic turn lacked an attributable managed Scratch
allocation. All implementation and verification were local.
