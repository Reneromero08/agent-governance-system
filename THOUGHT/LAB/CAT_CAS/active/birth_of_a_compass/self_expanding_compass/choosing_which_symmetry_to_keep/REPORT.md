# The phase can change while the first distinguishing digit stays fixed

FRAME: bridge
CONSTRUCTION INPUTS: clock alphabet, unresolved public row families, three-site grammar, paid calibration replies, miniature labelled families and tariffs
VERIFICATION INPUTS: locked choices, hidden responses, all offsets, complete substitution balls, distinct rivals and restoration
CARRIER: catalytic_tape
REPRO: python -B run72.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, which phase symmetries can a reader learn to preserve or break
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration and single-fault deployment using a reversible neural register

**Reader 72 solved 119 of 120 feasible deployments.** Among those
successes, 69 defeated every constant-step response. The other 60
instruments in the 180-case sweep were impossible even without faults.
The learner and the analyst agreed on all 251 feasibility decisions,
stopping points and, where feasible, correction tables. The 71 large
tests cover the uniform problem only. The price policy won one of its
three comparisons. A later analyst repair solved the missed case
without changing the learned table. The frozen score remains 119.

## What changed from Reader 71

On the [old socket](../discovering_the_phase_law/REPORT.md) the readings
were t+d and f(t+a d)+b d on a clock of size q. For the uniform problem
there is **no** example where only a nonlinear function can work.
If h = gcd(1−a,b,q) > 1, shifting t by q/h and d by −q/h leaves the
input and the added output drift unchanged modulo q. Every f fails.
Otherwise choose a slope k with k(1−a)−b coprime to q. At each prime
factor of q either 1−a vanishes and b does not, or only one residue
of k is forbidden. Combine allowed choices by the Chinese remainder
theorem. The affine map kt works. The [small tests](tests72.py) check
witnesses for all 89,439 triples with 2 ≤ q ≤ 64.

I therefore **changed the instrument family** to test whether the
reader could learn a different symmetry. The old contact still reads
r=t+d. The new one reads

    y_t(r) = f(t) + u_t + g_t r  mod q.

Each symbol t has an unknown offset u_t and rate g_t. A clean
calibration request returns only u_t + g_t r modulo q at the requested
address. The rate may depend on t. This is a deliberately structured
extension. No cross-domain transfer or claim about all phase systems
follows from it.

## The invariant and the generator

Write z_t = f(t)+u_t. The public family contains every uniform row.
Such rows with equal r give the same eight raw readings and the same
old reading on every triple. If two revised responses also agree at
that r, no amount of rewiring can separate them.

For a pair i,j put h = gcd(g_i−g_j,q). For every shared phase r,

    (y_i(r) − y_j(r)) mod h = (z_i − z_j) mod h.

This is a genuine invariant. Even reducing each reading modulo q
preserves it. **Zero means a collision at some phase.** Indeed, a
crossing is precisely a solution of (g_i−g_j)r = z_j−z_i modulo q.
Bézout gives a solution exactly when h divides the intercept gap.
These statements hold on any integer clock q ≥ 2.

Now restrict to q=p^e, p prime. Count digits from the least significant
end. For distinct rows, let k be the first digit at which the intercepts
differ, with positions starting at 1. They never collide exactly when
their rates agree through digit k. Consequently every common phase
preserves both that first differing position and its nonzero gap there.
Equivalently, with valuations capped at e,

    v_p(g_i − g_j) > v_p(z_i − z_j).

This makes the map from z to its associated rate a strict contraction
in the finite p-adic metric. Each map from z to the measured response
is an isometry. Only comparisons at the **same r** have this guarantee.

### An exact test using only the rate counts

Let N(j,b) count the symbols with g_t equal to b modulo p^j. Some
choice of f separates every uniform pair at every phase if and only if

    p^(e−j+1) divides N(j,b) for every b and every j from 1 to e.

On eight symbols all rates must have one parity, counts modulo four
must be multiples of four, and each exact rate must occur an even
number of times. Rates 0,0,2,2,4,4,6,6 work. Changing one 6 to 2
preserves the first two tests and breaks the last.

**Necessity.** At r=0 the intercepts z form a permutation. Every class
of z modulo p^(j−1) has p^(e−j+1) members, and by the pair rule all
of them must have the same rate modulo p^j. Each rate bin is a union
of whole classes.

**Sufficiency.** Sort the symbol addresses by the digits of their
rates, least significant digit first, with ties kept in address order.
Sort 0 through q−1 the same way by their own digits. Pair the lists
to assign the latter labels as z, then set f(t)=z_t−u_t. At level j
each rate bin occupies a consecutive interval starting and ending at
multiples of p^(e−j+1). Each intercept class from the previous level
is one aligned block of that size. No such block is split. This
gives the pair rule at all levels without searching the q^q tables.
[The analyst](expert72.py) assigns blocks recursively. The
[learner](rules72.py) sorts two lists.

### When can calibration stop?

Read r=0,1 in pairs, one symbol at a time. To test a partial list of
rates, round each exact count up to the next allowed multiple of p,
including equality. Merge siblings modulo p^(e−1), round to multiples
of p², and continue to the top. The resulting demand is the minimum
number of slots compatible with the observations. Each rounded child
is necessary. Conversely any padding required at its parent can go
down a single child path since every coarser block size is divisible
by each finer size. The root demand of a nonempty list is a multiple
of q. Demand above q certifies impossibility. Otherwise a completion
exists. The reader updates only the ancestors of each new observation.

Checking each depth separately fails. With q=16 and observed rates
0,0,0,0,0,0,2,4 the separate demands are 16,16,16,10. The nested
demand is 32. The two populated bins modulo 8 under 0 modulo 4
already require 8+4 slots. That parent therefore needs 16, and
the other parent needs 8 more before the final rounding.

For a guaranteed successful design with unrestricted u and g, two
calibrations per address are necessary. At an address seen only at x,
replace g by g+δ and u by u−δx. The same reply survives at x.
At x+1 the response changes by any chosen δ. Given any proposed f
we can force a collision with another symbol there. An unseen address
is at least as unconstrained. This lower bound concerns sound positive
certification under the given interface. It says nothing about a
known smaller distribution, noisy calibration or arbitrary nonlinear
dependence on r.

## How much did the Compass learn?

I derived the pair rule and the counting criterion, and used them
to design the search language. We gave the reader p and e, residue
bins, divisibility tests, 125 formulas for the exponent, 20 possible
ordering recipes, the partial-count update, a fixed probe order and
a wiring planner. The rule and the winning assignment were withheld.
The [tiny oracle](tiny72.py) backtracks over outputs by direct
collisions. Among 30,793 complete multisets for q=2,3,4,8,9 it found
79 positives. All positives and 771 sampled negatives trained the
reader. We also verified all 30,793 proper partial multisets against
completions derived from those positives.

The unique zero-error exponent within that language was e−j+1.
The unique zero-error construction sorted both lists by low digits
first. The runners-up each missed six examples. On development data
the learned ordering exposed an error in my first recursive builder.
It assigned slots before subdividing the remaining bins. I fixed it
and verified equality before freezing the [protocol](protocol.md)
and scoring sources in `ab22e1516`. This is assisted induction with
a strong mathematical prior. The two implementations are useful
cross-checks of the same conjecture.

The reader reopened Reader 71's stable circuit and recovered step 2.
It wrote five new rule and layout bytes plus six price-policy bytes
to reversible EIGEN_BUDDY weight pages. It read the decisions back
from actual deltas. The register recorded 11 writes, 24 page reads,
1,088 weight queries, 24,384 protected output checks and successful
parent restoration. These include repeated reads. The rule search,
planner and application of the decoded bytes run in software. This
experiment does not demonstrate a neural network inventing its own
search language or rewriting its training algorithm.

## Frozen results

| q | Cases | Feasible | Fully recovered | Recovered with no affine alternative | Calibration paid / full |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 28 | 20 | 20 | 9 | 210 / 224 |
| 8 | 32 | 20 | 20 | 12 | 450 / 512 |
| 9 | 28 | 20 | 20 | 12 | 446 / 504 |
| 16 | 32 | 20 | 19 | 12 | 866 / 1,024 |
| 25 | 28 | 20 | 20 | 12 | 1,204 / 1,400 |
| 27 | 32 | 20 | 20 | 12 | 1,450 / 1,728 |
| **Total** | **180** | **120** | **119** | **69** | **4,626 / 5,392** |

The 180 cases share 24 public panels. They are related controls.
The 119/120 rate is 99.17% of feasible cases. Every constant-step
function has the form kt+c and c cancels, so exhausting all q slopes
checks the entire class. At q=16,25,27, beyond the training sizes,
36 successful deployments required nonlinear f.

The scorer checked all 171 proposed plans including the two failed
ones, covering 54,824,792 clean and single-substitution histories
across all rows and drifts, including corruption of the reference.
A second checker tested minimum distance three using disjoint blocks.
All 169 passing plans and both failures matched. The full sweep
rejected 49 instruments early and saved 766 clean readings (14.21%).
Every feasible instrument used both full slices.

On 71 additional instruments of sizes 32 through 16,384 the reader
built 45 valid tables and refused 26 at the earliest incompatible
prefix. It used 244,810 of 299,806 readings. At large sizes we verified
the all-phase claim by checking every nested class via the theorem.
We did not build contact plans or enumerate all faults at those sizes.

### Did experience pay?

On 96 practice cases the reader fit ten routing policies per price
and rate class. Both table types existed on 24 varying-rate and 29
constant-rate examples. **Both classes chose the same policy.** Start
with the affine option if available and retry failure. For contact
prices 8 and 64 also challenge a six-contact result. Use the induced
option directly when no slope passes. There is evidence for price
sensitivity but none for a useful rate-class distinction here.

| Policy | Searches | Contacts | Total at 1 | Total at 8 | Total at 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Induced first | 121 | 566 | 5,434 | 9,396 | 41,092 |
| Affine first | 121 | 564 | 5,432 | 9,380 | 40,964 |
| Always try both when possible | 171 | 556 | 5,524 | 9,416 | **40,552** |
| Learned | 121 / 128 / 128 | 564 / 561 / 561 | 5,432 | **9,370** | 40,786 |

All attained 119. Totals include 4,626 calibration readings, two
units per requested plan and the specified price per selected contact,
including the failed attempt. Disabling early stopping adds 766 to
every cell. The first price ties, the middle wins by 10, and the
highest loses by 234. **Only the middle passed strict improvement.**
The challenge policy paid for seven additional plans to save three
contacts over affine first. Always trying both used 43 more plans
again and saved five more contacts. On these data the intermediate
choice beats both only for prices strictly between 14/3 and 86/5.
These breakpoints are a post-run explanation. The reader did not
learn them. Training, arithmetic, 1,151 slope trials and the cost
of evaluating unrequested plans for controls are outside this tariff.

## After scoring, turn the invariant into alternatives

The single miss was the fourth 16-symbol tilt panel. Its uniform
table passed. Both greedy wiring searches stopped with pairs still
too close for fault correction. I tried two separate repairs after
seeing that result. Neither changes the score.

**Generate more tables.** A permutation of z that preserves all
low-digit classes as a hierarchy preserves the pair criterion. At
each node one may independently permute its p children. There are
(p!)^((q−1)/(p−1)) such permutations. They all give distinct tables
from any valid z because z is bijective. The action is free.
For q=16, each of the 15 individual binary branch swaps preserved
the uniform guarantee. Three swaps, at (depth,residue) = (0,0),
(3,3) and (3,7), also produced a six-contact solution with the
original planner. The 15 plans covered 2,872,320 histories.

In fact we can [count every valid table](volume72.py). At depth j,
let s = p^(e−j+1). Each parent rate bin with N symbols owns N/s
distinguishable intercept blocks. Assign them to its child bins in

    (N/s)! / product over children c of (N_c/s)!

ways. Multiply these factors over all parents and depths, starting
with the root of size q. Finally multiply by the factorial of each
exact rate multiplicity to label individual addresses. An inadmissible
count gives zero. Every solution gives one such allocation, and the
block argument proves the converse. Independent line placement by
occupied cells matched all 30,793 tiny counts. For balanced rates
g_t = 2t modulo a binary clock each split has two choices, including
the last address assignments. The exact count is 2^(q−1), giving
128 valid tables at q=8 and 2^16383 at q=16,384. This counts uniform
solutions, not fault-tolerant wirings.

**Keep the table and change the contacts.** Each public row is a
constant background with at most one exception. Across a panel only
three sites can be exceptional. Use three revised triples on the five
other sites, then one old triple per pair of exceptional sites with
a fixed site as the third. Pick an order sensitive to either single
exception at every background, or decline if none exists.

- Different observed backgrounds already disagree in at least six raw sites.
- Equal observed backgrounds with distinct underlying backgrounds
  disagree on all three revised contacts by the uniform guarantee.
- Equal backgrounds and equal drift leave only local exceptions.
  A single exception changes one raw and two old contacts. Two
  different exceptions change two raw sites and at least one old
  contact that sees just one of them.

This [analyst wiring](repair72.py) passed all 120 feasible cases on
24 panels with the original induced tables, across 43,752,240
histories. It used 720 contacts. On the missed panel alone it passed
216,064 histories. A ternary that always returns its first argument
breaks the required sensitivity and the procedure declines. This is
a conditional construction. It shows the miss was a planning failure
and supplies a fallback to compete against on future data.

## Evidence and limits

The Markdown trial on the Lab board was active at handoff. Primon's
[raw consistency example](../../../../../_refactor/handoffs/PRIMONSWARM-20261215151827.md)
motivated checking values before reducing them. The reader rejected
−1, 4, 8 and 1.5 on a four-symbol input. Even valid symbols can hide
model error. Two q=8 calibration grids agree on both observed slices.
One changes only the unseen cell (t,r)=(0,2) from 0 to 1. The same
table now yields seven distinct readings instead of eight. The
guarantees require the stipulated law in r.

I used `/delegate` with `opencode-go/deepseek-v4.1-flash` for four
exploration reports and four implementation proposals. I selected
and implemented the design, tested the independent-depth alternative,
and replaced proof sketches with checked Lean statements. No worker
received held-out answers. [FormalGen](proof72.py) locked six
statements in [Lines.lean](Lines.lean), rejected six statement
mutations and returned `lean_kernel_verified`. This covers Bézout
over naturals and integers, exact crossing, preservation, fixed
residue and the calibration twin. The counting, construction and
wiring proofs here are mathematical arguments with computational
checks. They have not been fully formalized in Lean.

The saved [learner](learner72.holo), [paid probes](probes72.holo),
[choices](plans72.holo) and [scores](results72.holo) have SHA-256
sidecars. Recording took 105.68 seconds on this machine. A fresh
process replayed the full chain byte for byte in 98.97 seconds.
From this directory with the AGS Python environment and Lean 4.35.0
on PATH, run

```sh
python -B tests72.py
python -B run72.py check
python -B audit72.py
python -B proof72.py
python -B volume72.py
python -B repair72.py
```

## Next question

Can the Compass infer which part of a failed design is still
certified and generate repairs that leave that part intact?
Separate changing the table, changing the wiring and buying evidence.
Use fresh panels where the exceptional sites overlap differently,
freeze equal budgets, and include the six-contact fallback. Compare
with indiscriminate replanning and ordinary local swaps. A gain from
being handed the successful swap would miss the point.

carrier: catalytic_tape
geometry: preserve the unresolved family under every offset and isolate impossible responses by their common residues
tape-native loop: borrow the register, install induced rules, read them from the deltas, deploy and verify restoration
repro: python -B run72.py check
hardware dependency: none
