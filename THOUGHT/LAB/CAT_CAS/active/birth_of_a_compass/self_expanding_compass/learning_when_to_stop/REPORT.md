# Answer the request, retain the remaining possibilities

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict how changing coordinates alters the cost of a downstream decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software tasks with a supplied change of coordinates and a delayed request

The Compass answered both successive requests correctly on all
51,200 signed state and request combinations. In **22,380** of
them the first decision was settled while two hypotheses still
survived. Resuming from the [saved family](first.holo) required
one additional question in each of these cases. Keeping only a
representative would have caused **11,190** wrong later decisions.
The later request distinguishes every signed state. Choosing any
single representative loses exactly one state per two-member family.

The reader also learned to predict which changes of coordinates
would reduce its own first-response cost. On 1,024 worlds with
two wirings it saved **0.342 purchases per first response** over
immediate agreement in the original coordinates. That is about
0.2% of the baseline price. A direct null-space calculation
matched every linear result. Total purchases through the second
request remained the same as full identification from the start.

## How the controller measured itself

On the old tree, ask for the wiring toggled by one binary
character of the unknown relation. Count the purchases that can
be skipped by stopping on agreement. The [pilot](cost_pilot.py)
measured every character on the complete abstract families of
4, 16 and 64 relations. A supplied Walsh transform gave a
spectrum of the savings. Only one axis and its successive unit
directions had nonzero weights away from zero.

The [learner](introspect_cost.py) searched 216 forms. One matched
all three spectra. It predicts that the coefficients start at
two at the last direction and grow by four at each earlier one.
An extra direction matters for a bundle if any component needs
it. The candidate with that aggregation rule alone predicted
all development costs. The program extrapolated the following
savings per direction if all components agree. Values count
purchases summed over both wirings and all possible relations.

| Relations | Predicted possible savings | Independently counted |
| ---: | ---: | ---: |
| 256 | 256, 64, 16, 4 | 256, 64, 16, 4 |
| 1,024 | 1,024, 256, 64, 16, 4 | 1,024, 256, 64, 16, 4 |

The stopping rule was selected on all 272 ordered pairs of
abstract characters at the two smallest sizes. Premature
stops are charged an error for every conflicting signed state.

| Stop when | Errors | Purchases |
| --- | ---: | ---: |
| The state is unique | 0 | 40,736 |
| The wiring is known | 1,944 | 35,552 |
| The first requested route is settled | 648 | 38,144 |
| All requested routes are settled | 0 | 39,440 |

I supplied these alternatives, the transform, the search grammar,
the admissible invertible changes of coordinates and the greedy
basis builder. The chosen stopping and pricing program was written
as 12 bits into [inherited EIGEN_BUDDY weights](model.holo).
It chose the coordinate changes from the public task. It has
not demonstrated invention of the primitives or any advantage
of neural storage over a short instruction.

## Downstream check

A public request specifies which cuts of the underlying answer
change the routing of a matched pair of tasks. The true values
depend on the undisclosed continuation. The verifier recovered
them from independently generated answer labels using the public
names of the four classes. It checked the paired tasks and both
port assignments, translated each selected tree into actual
device menus and checked every possible reply. A separate
bottom-up calculation coalesced children with the same answer.
It recovered the first bill in every case. The [second packet](later.holo)
reopened the saved families in another process and resumed the
tree. The new tasks require full identification by construction.

| Relations | Full | Original + agreement | Random basis | Reordered axes | Learned | Direct |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 45.1523 | 45.0247 | 45.0130 | 44.8607 | 44.5586 | 44.5586 |
| 1,024 | 173.1631 | 172.8983 | 172.9870 | 172.8382 | 172.5563 | 172.5563 |

Means are purchases for the first decision over four layouts
and widths 1, 2 and r-1 under a uniform signed population.
The improvements were 2,864 / 6,144 and 8,404 / 24,576
respectively. Rank four reused a known search geometry on new
requests. Rank five was the extrapolation test. Its registered
minimum improvement was 0.1. All 160 linear forecasts matched,
including width r where no saving was possible. The counts are
finite populations sharing two search trees. The random control
uses one frozen basis per request.

The [structural check](verify_frames.py) found that every
internal node either still contains both wirings of some world,
or has two leaves with the same wiring and worlds differing by a
single unit direction on the first axis. Only the latter nodes
can save a purchase. For linear tasks a difference is irrelevant
exactly when it lies in the common kernel of the requested
parities. At most the kernel dimension many columns of a basis
can lie there. Assigning those columns to the highest weights
attains the bound. This proves optimality within the tested
basis changes for these trees. Alternative search trees and
other access models remain open.

## Where the model failed to help

All eight nonlinear AND requests triggered the supplied affine
check. The reader retained the original basis and answered safely.
This fallback beat the random basis on the four smaller layouts.
It lost on all four larger layouts, spending 1,415,716 purchases
against 1,414,608. **Knowing that the model does not apply did
not teach the Compass its replacement.** The next question is
whether the reader can derive a more expressive model from new
counterexamples and test its predictions before changing its
search. Keep the eight scored controls out of fitting.

## Resources and verification

| Relations | Full planning comparisons | Verified device menus | Sensor menus | Restored readings |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 793,580 | 3,582 | 1,061 | 1,527,744 |
| 1,024 | 24,667,726 | 11,682 | 3,485 | 9,778,688 |

One shared tree per size. Column selection compared 784 and
2,064 candidates over the respective linear requests. Development
planning used 30,086 comparisons before the counterfactual
rollouts. The weight update evaluated 1,972 derivatives across
986 constraints and changed 2,096 entries. The four new evidence
files total 2,330,574 bytes. No overall compute saving is claimed.

The verifier checked all signed states by partitions. It replayed
the first canonical world through the full selected tree under
both wirings on every request and layout. The 4,546 distinct
sensor menus deduplicate repeated physical purchases for the
same device and world in verification. The 11,306,432 restored
readings comprise 6,675,968 inputs, 1,541,952 each of intermediate
checks, rereads and output checks, and 4,608 planner readings.
Matched follow-ups required an additional 6,144 planner readings.

FormalGen and Lean 4.35.0 checked [five conditional facts](Decision.lean)
on agreement, conflicting later decisions, injectivity, resumed
cost and ordered savings. The first three are axiom-free. The
fourth uses propext and the last uses propext and Quot.sound.
The proofs do not certify the measured spectra or empirical
scores. Tests cover the model, basis, resume, rollback and proof.
[Scores](scores.json) include checks on 384 earlier trees,
144 controls and 15 outside tasks.

[Protocol](PROTOCOL.md) and pilot at `ef3a500d`, training and
policy code at `2359abc7`, weights, both requests and independent
scoring code at `fdf6aad2`. Reproduce with
`python -B run.py check` using Lab Python, single-threaded
linear algebra and Lean 4.35.0.

carrier: catalytic_tape
geometry: task agreement under changes of basis on a family of unresolved relations
tape-native loop: acquire signed replies, reverse the disturbance and verify restoration
repro: python -B run.py check
hardware dependency: none
