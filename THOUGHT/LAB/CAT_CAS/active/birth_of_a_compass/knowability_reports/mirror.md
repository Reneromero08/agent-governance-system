# Knowing that a measurement will work before knowing its answer

FRAME: readout
OFF-FRAME: reconstruction diagnostic on anonymous string services
CARRIER: catalytic_tape
REPRO: python3 -B audit_mirror.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, forecasting distinctions under inferred correspondences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim

Research-Gate: diagnostic conditional theorem and bounded falsification, no tuning or promotion

[Moonshot](GROWTH_TEST.md) · [Frozen test](MIRROR_TEST.md) b01f569a4 ·
[Controller](mirror.py) and [scorer](audit_mirror.py) 25f4d4cc9 ·
[Receipts](mirror_stream.jsonl) · [Packet](mirror.holo) · [Audit](mirror_limits.py)

**A question can be known to separate two services even when neither
answer is predictable.** The live controller made 25 forecasts on four
unfamiliar devices where its symmetry assumption held. All predicted
response histograms matched in every class. Three forecasts guaranteed
at least one new distinction. Two singled out an actual pair through
the predicted histograms. Zero links met the external causal criterion.

## One question, seen from inside

On the second device the controller had measured `;0b,,0 b`. It proposed
exchanging b and space, a map also retained from the first device.
Before sending `';0 ,,0b '` as question 16 (zero based), it predicted
the multiset {0, 1} in the cell containing services 10 and 18.
All earlier responses had tied them. The measured answers were 1 and 0.
Only the scorer knew that the services counted occurrences of 0b and
b-comma. Every feasible correspondence gave the same inequality.

On the third device, question 18 guaranteed at least two new pair
distinctions and found three. **No particular pair was forced by the
cell counts.** For example a four-item cell had two of each answer and
a three-item group still tied within it. Every selection of three
contains both answers, yet any particular two can match. This is a
second level of prediction. The value of asking can be certain even
when both the answers and the beneficiaries are uncertain.

## The invariant

For a proposed symbol permutation g, hypothesize that some service
bijection p obeys R(p(i),g(w)) = R(i,w) for every word w. Keep only
purchased pairs w and g(w). Group source rows by their responses on
the left and target rows by their responses on the right. Corresponding
groups must have equal sizes. A mismatch refutes g. A fit admits every
within-group bijection under these constraints. Additional constraints
such as consistency among several transformations may shrink this set.

For a paid source word u, the multiset of answers on a source group
therefore predicts the multiset on the corresponding target group
at the unmeasured word g(u). The controller can ask without picking a
matching. The guarantee is conditional. A black box can behave
differently on an unmeasured word while fitting the entire record.

Within a cell of n rows let T be the number of still tied pairs, E the
number of equal-color pairs in the forecast and P = n(n-1)/2. The number
of newly separated pairs is T minus the intersection of these two
pair sets, hence between max(0,T-E) and min(T,P-E). Bound the intersection
more tightly by allocating each tied group to colors. A balanced
allocation minimizes collisions if capacities are relaxed. Filling the
largest capacities first maximizes them for one group. Sum and repeat
with groups and colors exchanged. Neither simultaneous extremum has
to be realizable. Under a uniform random bijection the expected gain
is T(P-E)/P when P is positive. This is a ranking heuristic. The
algorithm ranks by guaranteed lower bound first, then truncated
expectation and shorter word. It can select a zero-guarantee word.

[Exhaustive check](mirror_bounds.py) covered all set partitions through
six items and all binary multiplicities. The 14,946 assignments represent
1,062,494 labeled matchings after accounting for same-color permutations.
All 1,836 intervals covered every outcome. In 82 cases an endpoint was
loose. The expectation check passed.

Within a cell, an unresolved pair must separate if all source colors
are distinct. If a color repeats, some within-cell bijection can give
the pair that color twice. More generally, for still indistinguishable
anonymous rows, any world giving them different readings has an
observationally identical counterpart exchanging their hidden identities.
Neither individual answer is then known. This holds even when both
worlds imply the same utility. [Lean](Mirror.lean) and
[FormalGen](mirror_proof.py) checked the conditional injectivity and
exchange arguments, without axioms. They do not verify the Python
implementation, the symmetry assumption or the experiments.
Certificate `1490d647c85af80d1f1b5dfd00efa5c3a5d629a418d8eedf8bc86151f318ea7c`.

## What the learner did

The agent received scalar observations from 30 anonymous services on
each device. I supplied a symbol-permutation language, the grouping
and scoring rules, seed inputs and memory policy. It aligned measured
words of equal length and response histogram, rejected inconsistent
letter correspondences and closed each partial path into a cycle.
It retained successful words and maps for the next device. No group
enumeration. Six nonempty projections of Spindle's eight stored
strings started the stream. No earlier responses or splice frequencies
were used. On these devices every singleton was uninformative, so
the singleton pass exposed every transposition as a candidate. The
learner selected among hypotheses. The language itself was supplied.

Every forecast was hashed before the call and recomputed from its
record after purchase. The four intact devices all range over ordered
pairs of distinct symbols. Applying the same symbol permutation to
both query and pair preserves the respective find, count, one-symbol
wildcard or suffix count response. The independent grader checked that
mapping directly. On 750 individual replies in the 25 live forecasts,
277 were forced by homogeneous cells. None of these forced answers
participated in a new split. The forecasts together yielded 85 new
pair distinctions. Eighteen forecasts yielded at least one. Reversing
reference order changed no live question or transformation.

## Causal and external checks

Cells below give priced work followed by remaining tied pairs in
parentheses. A request costs 16 plus input bytes. Each column calls
all 30 services. The goal here is a distinguishing suite, without a
second deployment stage. The tour covers length-two words directly,
then uses long random words. Roots disallows current-device transformed
words as sources. Cold clears prior words and maps on every device.

| Device | Live | Roots | Cold | Random | Tour |
|---|---:|---:|---:|---:|---:|
| Find | 13560 (0) | 10590 (0) | 9780 (0) | 4800 (0) | 2610 (0) |
| Count | 15600 (0) | 17310 (1) | 20340 (10) | 8640 (0) | 11250 (0) |
| Wildcard | 17340 (0) | 15180 (0) | 20340 (0) | 11520 (0) | 12210 (0) |
| Suffix | 8730 (0) | 10260 (0) | 10740 (0) | 5760 (0) | 4530 (0) |
| Broken symmetry | 16650 (91) | 16830 (78) | 20340 (45) | 23040 (78) | 22770 (78) |

Live spent 55,230 on the intact devices, versus 30,600 for the tour.
On count, removing the generator partition of parent 6 recovered every
pair via another route. On wildcard, removing parent 11 left one
pair unresolved, but recovered all 13 of child 14's own distinctions.
These are the two tested edges on the selected longest guaranteed paths.
The cold arm also generated paths of length two. No causal credit is
assigned to those untested paths.

On the broken device a nonsingleton input containing a returns a
constant. Four of eleven live histograms failed. Each contradicted
map was blocked. Every broad interval still contained the realized
gain, so checking only interval coverage would miss the failure.
Ten services whose underlying pair contains a can never separate.
Singletons miss every two-character pattern. Longer inputs either
trigger the constant or lack a. The ten tied rows account for 45
permanent pairs. Every other tie has a two-character witness using
the pair without a. Live left 46 avoidable ties. Cold reached the
exact floor. This is negative transfer for the combined memory policy.
The test does not isolate which carried item caused it.

## Reproduction and limits

The ledger contains all proposals selected, replies, forecasts, source
words, support changes, knockouts, competing arms and costs. Per-device
live columns were 19, 22, 24, 13 and 24. Each input was restored and
checked bytewise and by SHA-256. The planner evaluated 6,111 candidate
forecasts across the five live cases. Retained state peaked at 162
serialized bytes excluding the history envelope. Recording all arms
and controls took 1.77 s elapsed, 2.95 s user and 0.04 s system, peak
40,656 KiB. Replay took 1.73 s elapsed. The independent residual audit
corrects for the reversed port indices in the order control.

    python3 -B mirror_bounds.py
    python3 -B audit_mirror.py check
    python3 -B mirror_limits.py
    python3 -B mirror_proof.py

Ledger SHA-256 `07242003181304d1f290a88a4dc6c775d2a7b9cff4006dbb0f321f601a5945bb`.
OpenCode Go could not start without an attributable managed Scratch
allocation. I worked locally. No optimization or speed claim. This
diagnostic is separate from [Neon's prospective cost study](../../../../_research/gates/compass-symmetry/001.plan.json).

The open question is how a learner can determine which prior beliefs
to discard together after a failed forecast. Rejecting each failed
word transformation separately left it well behind a fresh start.
