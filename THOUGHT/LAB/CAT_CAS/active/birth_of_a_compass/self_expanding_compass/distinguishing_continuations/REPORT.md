# What a double failure tells the Compass

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use predicted replies to distinguish indistinguishable continuations and anonymous ports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners

A menu that fails on both anonymous ports can eliminate three
possible relations at once. On a device with **256 relations and
two wirings** the Compass used at most **87** purchases to
recover both. The best fixed sequence at the same allowance
recovered **130 of the 256 relations** under both wirings.
It needed 171 purchases for complete recovery.

Full minimax search achieved identical splits at every node.
The learner selected a smaller menu catalogue and needed fewer
comparisons to plan. The new access came from supplying repeated
diagnostics on one unchanged device. The reader did not invent
this interface, the counterfactual model or the training procedure.

## What was identified

Public calibration hides r independent directions. The resulting
4^r continuations agree on every calibration word. For each
device the [independent verifier](deployment.py) built every
generator partition and matched it uniquely to a predicted one
using its three balanced cuts on **all 1,024 words**, up to renaming.
It then counted outcomes from actual deployment labels and
binary questions without the learner's reply forecasts. Every
branch of all three adaptive trees retained exactly the expected
hypotheses, including branches beyond the random control's cap.

One success requires a unique relation and wiring, and then two
correct decisions on new matched tasks under each wiring. The
follow-ups alone require only the wiring. A smaller sufficient
family for that downstream objective could cost less. The fixed
bounds below apply to full recovery. The transfer score by itself
cannot establish that the recovered relation was needed.

| Worlds per device | Budget | Learned | Full minimax | Random adaptive | Best fixed | Fixed budget for all | Mean learned |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 3 | 4 | 4 | 4 | 4 | 3 | 2.25 |
| 16 | 7 | 16 | 16 | 10 | 10 | 11 | 4.9375 |
| 64 | 23 | 64 | 64 | 36 | 34 | 43 | 13.109375 |
| 256 | 87 | 256 | 256 | 124 | 130 | 171 | 45.15234375 |

These counts repeated on all four layouts per scale. The last
two sizes were withheld from program selection. The advantages
over the fixed upper bound there were 46.875 and 49.21875
percentage points. Random search used one frozen tree per size.
These are finite censuses. Layouts implement relabelings and new
physical inputs within one underlying geometry. No population
interval is implied.

The old comparison reader vetoed all 16 sources. The learned
first question alone resolved zero full worlds in each case.
Unresolved families deferred without unsafe actions. The two
matched tasks per device were verified independently, including
all four conditional releases. No follow-up result entered a tree.
Every device exposed its ambiguity directly through the calibration
table. The previous selector's veto adds no demonstrated information
over inspecting that table.

## Where the prices come from

The learner considered 186 programs on complete abstract families
of size four and sixteen. Its [weight update](model.holo) encoded
two useful types of tests and an order for comparing them.
It favors the smallest worst branch, then the smallest sum of
squared branch sizes, then more immediate resolutions. One type
gives a single winning planner on two local worlds. The other
gives both winners on three. Neither sees the remaining worlds.
A joint hit narrows the relation but leaves the wiring open.
An exclusive hit identifies the wiring. A double failure removes
the hit set. The initial uncertainty and every conditional family
remain in [the sealed trees](trees.holo).

The [independent census](truth_census.py) checked all 2,000,250
ordered triples modulo output complements on three signs. It
reproduced 25 reply profiles, including 1,977,450 silent triples.
On a deployment panel one row per latent vector makes each
three-sign input equally frequent. A continuation outside their
span has conflicting labels at some identical inputs. Inside the
span the four local possibilities reduce to the abstract census.
These restrictions matter for all the following bounds.

* For fixed tests every resolved world requires an exclusive hit
  to identify orientation. Worlds with only one total hit need
  distinct exclusive columns. Counting at most two hits per
  exclusive column and three per joint column gives twice the
  number resolved at most three times the number of tests. Two
  overlapping pair tests can resolve a triple. The sealed fixed
  construction attained the bound at every tested allowance.
* Along a path of double failures, each experiment can remove
  at most three worlds. The last can finish only one, since two
  exclusive hits leave two possible worlds per wiring. The
  penultimate can remove at most two, since a joint hit on three
  leaves six signed states for one four-valued reply. The resulting
  minimum is at least ceil(N/3) + 1 for these sizes. Both
  successful trees attain it.
* A [post-score calculation](mean_cost.py) drops all spatial
  restrictions and lower-bounds the sum of depths on both wirings.
  A test costs 2N at the root. Its zero branch recurs on the
  remaining worlds. An exclusive hit on one finishes immediately,
  one on two costs at least four more signed purchases. A joint
  hit on k leaves a fresh paired problem of size k. Constant
  experiments can be skipped. The minima were 18, 158, 1,678 and
  23,118. Both policies attained each minimum. This is additional
  analysis outside the registered success criteria.

FormalGen and Lean 4.35.0 checked [five statements](Replies.lean).
The fixed count and two adaptive bounds use propext and Quot.sound.
The preservation and indistinguishability lemmas use no axioms.
The arithmetic relies on the capacity and branch premises above.
The empirical census, geometric reduction and average bound are
outside the Lean certificate.

## Costs and provenance

| Worlds | Learned comparisons | Full minimax | Signed purchases | Of which double failures | Sensor menus across four devices | Restored readings |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 50 | 120 | 18 | 8 | 36 | 6,800 |
| 16 | 1,620 | 3,665 | 158 | 92 | 316 | 108,160 |
| 64 | 28,416 | 64,314 | 1,678 | 1,388 | 484 | 336,064 |
| 256 | 793,580 | 1,864,362 | 23,118 | 21,932 | 668 | 888,640 |

The first four numeric columns after size count one shared tree
and its full signed population. Sensor replay checked every
world at four and sixteen, then the first eight and first four
canonical worlds per device respectively. Wiring swaps reuse
the same measured pair. Across 1,504 distinct device, menu and
world combinations the restored acquisition count includes
751,088 raw inputs, 190,752 intermediate checks, 190,752 rereads,
190,752 output checks and 16,320 planner readings. Follow-ups
used a further 6,144 planner readings. The checker compared
4,908 device and menu pairs by partition arithmetic across all
worlds. This separates the measured subset from the exhaustive
mathematical check.

Program selection cost 403,736 development comparisons. Fitting
the eight-bit selection to the inherited EIGEN_BUDDY reader took
1,960 scalar derivatives over 980 constraints, changing 2,096
parameter entries. The program is selected externally then
written to weights. No advantage from neural storage over a plain
integer has been established. Comparison counts exclude building
and verifying the catalogue, materializing trees, sensor costs
and the earlier lineage. There is no claim of end-to-end speedup.

[Protocol](PROTOCOL.md) and pilot at `13b71294`, training and
proof code at `277ba856`, frozen trees, weights,
[conditional moves](actions.holo) and independent deployment at
`b6d0d982`. The four new evidence files total 515,445 bytes.
[Scores](scores.json) include regression checks on 384 earlier
trees, 144 controls and 15 outside tasks. Reopen checks the
previous packet and absence of the new instruction after rollback.
Reproduce with `python -B run.py check` using Lab Python, one
linear algebra thread and Lean 4.35.0. Run
`python -B mean_cost.py` for the separate average bound.

## Next question

Can the reader itself detect which unresolved differences can
change the next decision and plan accordingly? Require tasks on
which discarding an apparently irrelevant direction causes a real
error. Retain all evidence even when several possibilities license
the same decision. Keep these evaluations out of fitting.

carrier: catalytic_tape
geometry: candidate continuations of an observed two-coordinate relation and their possible port wirings
tape-native loop: acquire signed replies, reverse the disturbance and verify restoration
repro: python -B run.py check
hardware dependency: none
