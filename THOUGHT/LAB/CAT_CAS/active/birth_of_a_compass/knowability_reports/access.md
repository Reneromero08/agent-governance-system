# Can paying for a reference teach the Compass to replace it?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_reference.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when an extra reference can be replaced
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible tables with declared extra sensor access

Research-Gate: diagnostic finite theorem and counterexamples, no tuning

**An unnecessary purchase can generate an experiment for the next world.**
Across 14,335 fresh worlds the Compass bought 6,264 extra references.
The minimum with hindsight was 6,246. Every one of the 18 excess
purchases generated a portable recipe that removed that excess on replay.
The continuous run still pays for those mistakes. Withholding all paid
access left 5,387 fresh worlds unresolved.

[Persistent objective](GROWTH_TEST.md) · [Frozen test](REFERENCE_ACCESS_TEST.md)
b3d5dc216 · [Learner](access.py) sealed at 23fb79473 ·
[Complete census](access_results.json) · [Independent replay](replay_access.py)

```sh
python3 -B audit_reference.py check
python3 -B replay_access.py
```

## The turning point

In five-state case 114 the learner paid to recognize both b and c.
Its completed model showed it could have recognized b by making F(c,c)
and using that as a control. It kept the recipe. In the very next world,
the control made F(a,F(c,c)) identifiable as b. The learner bought only
the marker for c. Its first new instrument arrived after twelve readings.
It finished with a verified table after 92 readings and 610 combinations
including undo. Both worlds were static. No teacher wrote the recipe
or selected a later problem in response to the first.

For each world we supply distinct stocks, a singleton lamp for stock a
and an interface to buy a singleton lamp for another stock. A purchase is
**new physical information**. It grants one kind of test in this world,
with every subsequent reading still charged. The assignment is to predict
the original lamp on every finite recipe. The learner must also provide
positive evidence for the entire reachable product table. No hidden state
count, state labels, grader, graph or component assignments enter training.

### How a measurement makes its successor

For fixed right ingredient r, T(x) = F(x,r) is a permutation. A probe
P that lights on exactly x names x. Suppose T(x) has no existing name.
Use the [inherited repeated command](transport.md) until P applied
after m steps lights again. Now the probe that applies m-1 steps and
reads P names T(x) uniquely. Reversibility guarantees this return in a
finite world, although the budget may expire first. Each successful
new name becomes both a preparation and an instrument.

The Compass closes its named states under all stocks and named controls,
tries retained control recipes when a stock is still missing, then buys
the first missing marker if necessary. If all stocks are named and every
product of named preparations has a positive match, structural induction
certifies every finite recipe. A test that merely failed to distinguish
two samples is never accepted as equality.

After success it replays a purchase decision on **its own table**.
If it paid too much, it searches subsets of prepared samples for a smallest
set of extra controls sufficient to reach the minimum. Only their recipes
travel. These subsets minimize count among the current representative
preparations. Shorter spellings or other learners might exist. We provided
the transport construction, certificate requirement, credit assignment,
subset search, access interface, stock order and memory rule. The Compass
decided which probes and samples to make, when to request access and which
expressions to store. It did not invent the new sensor or its search rule.

## The invariant

Make a graph on the reachable physical states. Join x and F(x,r) for every
reachable right operand r. **One calibrated marker per component is
necessary and sufficient for finite certification over the unbounded
family.** Stock a already supplies one. This counts types of access,
not how many experiments are needed to get the certificate.

* Each component contains a stock. Follow the left branch of a recipe.
  Each combination stays inside the same component as its left argument.
* Given one marked stock per component, every reachable point can be
  named with a finite test using suitable right ingredients. Each edge can
  be traversed backwards by a finite positive power of its permutation.
  All required controls are themselves finite recipes. Without a size
  bound one can enumerate recipes fairly for a finite positive table.
  Existence does not tell the learner which controls will be useful.
* Suppose an entire component lacks a marker. For any finite transcript,
  attach a counter longer than every queried recipe to the states of that
  component. Every left update within it advances the counter cyclically,
  applying the old permutation on the original coordinate. Controls use
  their original coordinate. Marked components keep their original actions.
  The starting copies have counter zero. No queried recipe reaches the last
  counter position. That position is reachable by repeatedly applying a
  stock control to a stock in the component. In just that new control
  column, exchange two outputs to flip the lamp result on a. Every column
  is still a permutation. The old readings all agree and one future
  prediction differs. This extends the [last dark group](transport.md)
  beyond a single unknown state. It relies on no supplied size bound.

### Why a perfect purchasing rule is impossible here

On an identity world with stocks a and b, the b component needs a marker.
A terminating learner must decide to buy after a finite number of tests.
Replace b by a long dark cycle and let the last dark control connect a
to the cycle. The same tests give the same answers. In the new world a
single marker suffices. The learner buys unnecessarily on one world or
waits forever on the other. The replay checks delayed connections at
3, 9 and 129 steps. This is a worst-case theorem, not a claim that every
particular purchase was unavoidable.

### Why the mistakes can teach

With a fixed recipe library, processing stock i costs one marker exactly
when i is outside the closure of the preceding stocks under all stock
controls, the library, and the samples they generate. This closure is
independent of which earlier stocks required payment. Adding controls
can only enlarge it. Granting every reachable preparation as a control
attains the component minimum. The learner has those preparations after
certification. Thus on the same world a correction that attains the
minimum cannot be invalidated by later additions, ignoring budget caps.
This explains the replay result. It gives no automatic guarantee that a
recipe will help on a different world or be cheap to try.

## Complete finite evidence

Two stocks in the 216 teaching tables and 6,560 four-state tables.
Three in the 7,775 five-state tables. Fresh panels enumerate all specified
nonidentity combinations of three-cycles or neighboring exchanges per
column. See the protocol for the exact traversal. One persistent run.
No cap was reached. All access-enabled arms certified every world.

| Policy | Four-state purchases | Four-state reads | Five-state purchases | Five-state reads |
|---|---:|---:|---:|---:|
| Component minimum with hindsight | 224 | — | 6,022 | — |
| Continuous learner | 226 | 353,840 | 6,038 | 1,426,230 |
| No recipe memory | 800 | 333,138 | 7,345 | 495,910 |
| Try all stock pairs | 332 | 361,928 | 6,412 | 1,016,538 |
| Buy all immediately | 6,560 | 272,862 | 15,550 | 423,480 |
| Freeze two-stock library | — | — | 7,345 | 749,080 |

**Transfer failed on the changed stock vocabulary.** The inherited
two-stock library alone saved zero purchases across the five-state
panel, at 253,170 extra readings versus no memory. The learner added 16
recipes during that panel. It spent less than the no-memory policy on
1,235 worlds and saved 1,307 purchases. Against all stock pairs it paid
less on 376 worlds and more on two. In case 114, for example, the pair
baseline already had the needed recipe. These counts depend on the traversal order.

On four states the learner matched the minimum in 6,558 worlds. On
five states it did so in 7,759. Independent saturation checked every
policy's purchase count, with one illustration and digest per arm in
the census where available. The final library contains 20 expressions
(112 characters). It would suffice for the hindsight minimum on all
cases in the census with compatible alphabets, as a retrospective
calculation. That is not the online score.

With purchases denied and the same memory available, 6,334 four-state
and 2,614 five-state worlds were certified. Only 6,336 and 2,616 were
possible respectively with the initial sensor. Withholding uses the
live learner's prior library, including earlier paid discoveries.

### Work and controls

* Teaching cost 20 extra markers, 5,384 reads and 34,916 operations.
  The previous inverse rule is a shared input. Its original acquisition
  costs are in the prior report.
* Live four-state and five-state runs used 3,729,104 and 14,206,918
  combinations with rollback. Pair controls used 3,721,792 and 7,855,094.
  No memory cost 3,144,012 and 3,406,630. Prepayment cost 1,561,308 and
  1,693,340. The live learner simulated 230 and 5,191 control sets.
  The five-state ablation added 242,299 reads, 2,342,196 operations and
  1,397 purchases. Retesting only the 18 fresh corrections used 4,198
  reads and 57,828 operations. Verifier work is offline. The census
  records cumulative query text, excluding runtime allocation overhead.
* Counting reads plus a price per purchase, the five-state advantage
  over the pair control requires a price above 409,692 / 374, about
  1,095.43 reads per marker. Operations and memory can shift that
  threshold. This is no general cost win.
* The strongest strict chain here was **one**. We required a pair that
  survived every shorter probe, allowing both input positions, every
  reachable partner and the final set of physical lamps. We blocked
  the predecessor predicate up to complement for candidate longer links
  and allowed replanning. No longer chain passed. More positive names and
  fewer purchases do not establish deeper autonomous recursion.

[Neon's Wave 41A](../../../../_refactor/handoffs/NEON-20261221010900.md)
also separates splitting a known witness from settling every case. Its
saved ordered-pair results split all 44 twins but gave a precise test
for 32 profiles. This bench has different observations. Here a correct
answer on a given world and a finite certificate likewise come apart.
The board was checked at start and handoff. OpenCode Go's dispatcher
stopped before delegation because the automatic continuation had no
managed Scratch allocation. Implementation and verification were local.

## The next question

The learner stored strings tied to a particular stock vocabulary.
Can it discover what role a useful recipe plays, then instantiate that
role after the number, names and order of the stocks change? The critical
control is a learner that tries every pair. Include sensing costs and
earlier paid experience in any comparison.
