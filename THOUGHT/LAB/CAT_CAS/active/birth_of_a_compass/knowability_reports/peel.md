# Peel | What a failed plan tells us about every other plan

FRAME: readout
OFF-FRAME: sparse interventions on hidden finite controllers
CARRIER: catalytic_tape
REPRO: python3 -B audit_peel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating order constraints from failed predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software controllers, no hardware claim

Research-Gate: diagnostic exact sparse representation theorem and counterexamples

[Persistent goal](GROWTH_TEST.md) · [Frozen protocol](PEEL_TEST.md) · [Previous experiment](shuttle.md)

**The Compass found a valid sensor order for 67 of 90 controllers and
a contradiction for each of the other 23.** Fixed ascending execution
worked for 25. Two 37-sensor controllers each had 35 forced choices
working backward from the output. A direct planner found the same
answers. Erasing the library cost no solutions. This demonstrates
replanning inside a supplied strategy. No chain of 35 independent
learning breakthroughs follows from that result.

## A failure that rules out an entire family

Device 0 has three sensors. At (1,1,2) the answer is 2. Resetting
sensor 0 gives 0. At the all-zero input the answer is also 0, but
activating sensor 0 alone at 1 gives 1. If sensor 0 comes last, its
update would have to turn the same old state and the same reading
into both 1 and 2. The same experiment rules out sensor 1 last.
The Compass changed its proposed execution from 2,1,0 through 2,0,1
to 1,0,2. Every experiment involving only one or two active sensors
agrees with device 1, which accepts the original plan.

This works because a register already using all q states to distinguish
q possible baseline answers cannot secretly encode another distinction.
Any alternative representation has to respect the same conflict.

I supplied the baseline idea, the probe limit, the rule that turns
a contradiction into an order restriction and the greedy proposal
method. The [learner](peel.py) chose orders, inferred update tables,
located failed steps, generated restrictions and replanned without
access to the hidden trees. The choice of which nonzero patterns to
try first persists across devices. A direct test of all last choices
was reserved for the [checker](peel_check.py). The register here has
programmable tables. Shuttle required instructions from the device.

## Sparse completeness theorem

Assume the hidden function F is a tree on n independent q-valued
sensors, each appearing once. Internal symbols also take q values.
Fan-in is at most r. With all other inputs at zero, each individual
sensor attains every output. Deployment reads each sensor once in
a fixed order with one q-state register and arbitrary stage-specific
updates. Let d = max(3,r).

**It suffices to observe assignments with at most d nonzero sensors
to decide feasibility and, when feasible, to program the register.**
The claim covers every assignment, including inputs never queried.
It does not cover repeated leaves, adaptive orders or missing
single-sensor coverage.

1. **A canonical state.** After any nonempty prefix, set all unread
   sensors to zero. The map from register to final output under that
   suffix is onto by single-sensor coverage. On q states it is bijective.
   Relabel the register by that output. Thus, for a proposed last
   sensor i, a necessary law is F(x) = D(F(x without i), b), where
   b is the output of i alone. One other sensor j can realize every
   old value. Varying j and i determines D uniquely. Write e for
   the all-zero answer. Then D(u,e) = u and D(e,b) = b.

2. **Normalize the tree.** Label each internal signal by the root
   answer obtained when everything outside its subtree is zero. This
   change of coordinates is bijective by the same coverage argument.
   Every normalized gate with one varying input now passes that input
   through unchanged. Fixing some leaves at zero preserves the conditions.
   Prune constant branches and contract unary gates.

3. **Test a whole ancestor.** On the path from i to the root, fix the
   sibling values at a gate and write h for its resulting unary action.
   With i alone in its own branch, use one leaf in each sibling branch
   to set those values. At most r live sensors suffice. Everything
   outside this gate is at baseline. The proposed last law then implies
   h(u) = D(h(e),u) for every u. This proves the desired transport at
   the bottom gate.

4. **Push through higher gates.** At a higher gate choose one other
   leaf inside the path child, one in a sibling and i itself. Their
   normalized singleton outputs can be arbitrary u, w and b. The two
   leaves inside the child give D(u,b) by the pair test. The preceding
   gate identity and the three-leaf test therefore give

       D(w,D(u,b)) = D(D(w,u),b).

   Substituting w = h(e) yields h(D(u,b)) = D(h(u),b). Apply this
   successively up to the root. A tree with no higher gate only needs
   step 3. The proof uses three readings even for a binary tree.

5. **Replanning is complete.** Any legal last choice can be removed.
   If a plan exists, fix this sensor to zero in that plan and absorb
   its constant transition into an adjacent programmable step. Conversely
   append the legal update to any solution of the restriction. Hence
   every legal last choice in a solvable restriction has a completion.
   If no choice works, that restriction is an obstruction to every
   order of the original problem. Agreement of a proposed fold on the
   sparse grid implies the last law there, including the zeroed
   subproblem. Repeat the proof by induction.

A failed prediction must have a first inconsistent step along the
zero-filled prefixes. Its two conflicting readings rule out that
last sensor whenever their supporting sensors are still present.
After removing other sensors a rejected move can become legal again.
Each conflict rules out the current plan permanently. The grid has
at most sum over k from 0 through min(d,n) of binomial(n,k) times
(q−1)^k entries. Each recorded exclusion needs at most d other
sensors, counting the reference. Thus even the number of distinct
exclusions is polynomial in n for fixed d. The implementation has
additional explicit budget caps.

**Sharp intervention size.** The two bracketings above require three
active readings even for binary gates. For r at least three, addition
modulo three on r inputs and a gate changed only on the all-ones
tuple agree through r−1 active inputs. Pair data force addition for
every possible last step, which the changed entry contradicts.
On a larger additive controller one can hide such a gate on any r
leaves, changing any one all-active entry. Under an r-active limit,
each corresponding probe is necessary to exclude its own alternative
on that baseline. This is a worst-case bound under the stated promise.

## What was forced, and what the learner knew

| Panel | Consecutive forced last choices, maximum | Evidence |
|---|---:|---|
| 3–4 sensors | 1 | Full residual oracle |
| 6 sensors | 4 | Full residual oracle |
| 15 sensors | 13 | Sparse identity test |
| 24 sensors | 22 | Sparse identity test |
| 37 sensors | 35 | Sparse identity test |

The last two sensors can always trade places with a changed table.
On devices 86 and 87 every preceding choice was unique. This leaves
exactly two feasible orders each. The full checker allowed every
alternative register encoding and tested every replacement for each
selected last sensor. For the small cases it counted distinct future
functions at every subset cut, then counted paths of width at most q.
All 51,912 orders across 78 small devices were covered, including
13,066 valid orders. All 52,758 small input rows were evaluated.
There were 64 further random assignments on each of 12 large devices.
All 40,104 evaluated assignments on compiled devices matched.

The [post-run audit](peel_evidence.py) found a gap. The stored
exclusions alone forced **zero** initial choices on every large
controller. They suffice to find a plan. They leave alternatives
unexamined once a working plan appears. Across all 67 successes the
longest forced prefix from these explicit rules was four.

On device 86 I used the found order to inspect triples consisting of
its first sensor and each successive adjacent pair starting at positions
two and three. The readings reject both earlier members as last in
each triple. Restricting a full plan preserves relative order, so the
35 triples force the whole sequence except the initial swap. The
reconstruction read 283 distinct entries already covered by the
64,899 paid probes. This is a certificate for necessity given an
existing order. It does not discover the order or certify the full
function on its own. The learner did not build this proof.

## Costs, controls and negative results

| Strategy | Compiled | Contradiction or rejection | Wrong programs | Probes | Proposals |
|---|---:|---:|---:|---:|---:|
| Persistent | 67 | 23 | 0 | 343,594 | 1,384 |
| Empty library | 67 | 23 | 0 | 343,532 | 1,218 |
| Fixed ascending | 25 | 65 fixed-order rejections | 0 | 132,928 | 90 |
| One less active sensor | 69 | 21 | 17 | 32,834 | 900 |
| Direct last-law audit | 67 feasible | 23 | — | 455,506 | — |

The direct audit tests all legal alternatives using 2,880,445
last-step comparisons. It deliberately collects the complete grid.
Its decisions match the learner. A direct implementation could also
stop early on contradictions. All successful live cases needed the
entire grid, 341,589 readings in total. Negative cases used 2,005.
Reducing the intervention size produced 15 wrong programs on solvable
cases and two false acceptances. No cap was hit.

Persistent versus cold used 1,698,092 versus 2,648,340 plan-example
comparisons, 520,919 versus 272,597 exclusion checks and 257,877
versus 203,931 proposed transition cells. Persistence cost 62 extra
measurements overall. The 1,294 failed live plans generated 750 pair,
540 triple and four quadruple probes that exposed errors. Deployment
reads n inputs and uses at most n tables of q squared cells, one
writable q-state register and a fixed instruction schedule. The
learner has additional working memory for queries and hypotheses.

The software sensor uses a borrowed byte, one XOR and its inverse
per read, checking restoration. The final packet is 26,578 bytes.
Cumulative serialized packet sizes were 1,266,004 bytes. Original
process CPU seconds by stage were 6.077 live, 0.091 packet processing,
7.314 cold, 0.487 reduced grid, 1.573 fixed, 7.907 direct, 3.023
validation and 0.011 archive. Reported peak RSS was 420,704 KiB on
record and 103,496 KiB on replay. These are process observations,
without a speed claim or isolated learner memory estimate.

## Reproduction and limits

[Plan](PEEL_TEST.md) at 17cce2564. [Driver](audit_peel.py) and solver
at cde023f53. The [trace](peel_stream.json) contains hypotheses,
counterexamples, programs, independent alternatives and work counts.
The [packet](peel.holo) contains probe preferences and their history.
Run beside this report with the Lab Python environment.

```sh
python3 -B -W error audit_peel.py check
python3 -B -W error peel_check.py
python3 -B -W error peel_evidence.py
python3 -B -W error peel_proof.py
```

[FormalGen](peel_proof.py) rejected a statement mutation and the Lean
kernel checked [four components](Peel.lean). They cover agreement under
a saturated finite decoder, propagation through one gate and a whole
path given the local identities, and removal of a choice under hereditary
legality. The derivation of the identities from sparse data, the tree
normalization and the harness are outside those kernel checks.

**Decision.** Close probe-pattern reuse as an explanation for extra
capability here. The next question is whether a learner can turn its
successful plan into a compact experiment that eliminates rival plans
on an unfamiliar task, and recognize when its own test language lacks
the power to settle the issue. Require the learner to produce that
certificate itself. Replaying my chosen triples would give it the answer.
