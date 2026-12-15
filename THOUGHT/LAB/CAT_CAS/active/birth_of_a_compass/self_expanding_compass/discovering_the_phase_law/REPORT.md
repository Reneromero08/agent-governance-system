# The Compass built doubling, then needed tripling

FRAME: bridge
CONSTRUCTION INPUTS: unresolved families, anonymous switch tables, calibration responses, contact grammar, fault budget and reversible pages
VERIFICATION INPUTS: sealed circuits and deployments, fresh clocks, physical drifts, all substitutions, counterfactuals and parent bytes
CARRIER: catalytic_tape
REPRO: python -B run71.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader compose a new phase response and test competing extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register

**Three hypotheses passed. The memory cost hypothesis failed.**
The reader found a response equivalent to phase doubling in 24 of 24
four-symbol frames. Without the preference for a consistent response
to translation it found doubling in zero frames. Both choices passed
the 224 earlier deployments. On new instruments both adaptive searches
reached the ceiling of 172 out of 224. The strongest possible fixed
table per clock size can cover only 132 in this setup.

## What is invariant?

The [Reader 70 result](../learning_to_break_a_symmetry/REPORT.md#what-beat-it)
and [Gain.lean](../learning_to_break_a_symmetry/Gain.lean) address the
old interface. The word *invariant* needs a specified transformation.

| Quantity | What happens |
| --- | --- |
| Two readings u, v acquire the same offset d | Their difference stays u−v. This is the invariant. |
| A response maps t to kt+c | A shift s at its input moves its output by ks. This is equivariance. |
| Two possible worlds differ by s and their offsets compensate by −s | The old reading agrees. The new reading differs by (k−1)s on the original interface. |
| The response, drift placement or alphabet changes | The set of invisible shifts can change. This is how a new measurement helps. |

In particular, **(k−1)s is independent of the initial phase and common
choice of origin, for fixed k and s**. It changes with s or k. It is a
law for the residual between two explanations. The operation that
doubles phase is a construction. The success rate and search cost
are measurements. Those play different roles.

For a q-symbol clock write the old observation as t+d and the new
observation as f(t+a d)+b d, all modulo q. Compare the two explanations
(t,d) and (t+s,d−s). For any affine response f(t)=kt+c the difference
between the new readings is

    Δ(s) = [k(1−a)−b]s mod q.

The old formula is the special case a=0, b=1. The shifts that remain
invisible form the kernel of this map. There are gcd(k(1−a)−b,q)
such shifts, including zero. Only the trivial kernel separates every
uniform pair. A complete one-fault deployment still needs enough
independent differences on all other rows. The reader never receives
this formula. The [checker](replay71.py) uses it after selection.

## What was supplied and what emerged

The [protocol](protocol.md) and all scoring code were committed as
`e8dab6e97` before the run. No response was supplied as a target to
[the synthesizer](discover71.py). We supplied anonymous gate tables,
a breadth-first composition algorithm, the calibration task and three
ranking criteria. We supplied the later signed extrapolation procedure
and phase mixers. The machine selected the programs, checked where
the two extrapolations failed, composed replacements, certified
invisible pairs and planned contacts.

Each calibration requires the old and revised symbols together to
distinguish all possibilities (t,d). The first experiment used all
24 labelings of a cycle, a swap and a directed merge, in randomized
gate order. These are related frames of one problem. The code visited
all 256 reachable functions per frame, with 768 attempted extensions.
Exactly 24 functions separated the calibration pairs in each frame.
No individual gate worked. Removing the merge left no valid function.

### 1. Discovery passed under the stated preference

| Choice | Doubling up to origin | Gate count | Prior deployments | Extra contacts |
| --- | ---: | ---: | ---: | ---: |
| Shortest valid program | 0/24 | 3 or 4 | 224/224 | 860 |
| Most distinct outputs | 0/24 | 3 or 4 | 224/224 | 860 |
| Most consistent one-step changes, then most outputs | 24/24 | 6 | 224/224 | 896 |

One actual circuit from the first frame makes the construction concrete.
Start with the symbols 0,1,2,3. Swap 0 and 1, rotate by one, merge 0
into 1, rotate twice, then merge 0 into 1 again. Its table is
**[1, 3, 1, 3]**. Subtract its output origin 1 and the result is
[0, 2, 0, 2]. The shorter program returned [0, 0, 3, 1].

The stable ranking first minimizes the number of *different* increments
over all cyclic one-step changes. This is strong prior information.
[Shift71.forced](Shift.lean) shows that a uniform nonzero step and
separation of a half-turn force the step to equal two on this clock.
The reader constructed a circuit implementing that constraint. We
cannot claim it independently chose the principle of equivariance,
or that the objective selects doubling without our design. The
shorter programs achieved the same score for 36 fewer contacts.
All three kept the 86 existing working plans unchanged.

### 2. The competing extensions separated

Recover the first program from the neural register. Normalize its
output origin. Carry the two signed representatives of its observed
step strictly between −4 and 4. The signed range is a design choice.
There are infinitely many integer representatives without a bound.

At four phases, +2 and −2 give identical tables. On the original
interface their residuals are s and −3s. The negative extension loses
information precisely when 3 divides q. At six phases a shift of two
still gives two on the first rule and zero on the other. Across the
eight clock sizes, +2 solved 32/32 deployments on that interface
and −2 solved 20/32. Reversing the output drift reversed those scores.
Four-phase observations alone could not settle which extension to use.

### 3. Recomposition passed

Eight clock sizes (4, 5, 6, 7, 8, 9, 10, 12) times seven drift
placements times four panels. Cases for different placements reuse
the same four panels at each size. These are matched comparisons.
Each public family contains all uniform rows plus three nearby orbits.
The ternary laws and site presentations are fresh. A program must
work for the entire family and every drift. No rerolls.

| Drift placement (a,b) | +2 | −2 | Constant | Identity | Transfer | From scratch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (0,1) | 32 | 20 | 32 | 0 | 32 | 32 |
| (0,−1) | 20 | 32 | 32 | 12 | 32 | 32 |
| (0,2) | 0 | 12 | 12 | 32 | 32 | 32 |
| (0,4) | 12 | 8 | 12 | 20 | 32 | 32 |
| (−1,1) | 20 | 24 | 32 | 32 | 32 | 32 |
| (−1,2) | 12 | 8 | 12 | 0 | 12 | 12 |
| (1,0) | 0 | 0 | 0 | 0 | 0 | 0 |
| **Total of 224** | **96** | **104** | **132** | **96** | **172** | **172** |

The transfer search used the positive lift on 24 of the 56 mounts,
the negative on nine, the original input on eight and a newly composed
program on two. It refused on 13. Each mount covers four panels. Of
the 43 feasible mounts, every response produced a verified design
on every panel, within six distinct three-site supports.

**Where tripling came from.** On six- and twelve-phase clocks with
(a,b)=(0,4), neither lift nor the unmodified input passed calibration.
The reader combined the positive lift with the original input using
one anonymous mixer. This produced the table for 3t. Its residual
is −s. All eight deployments passed. Fixed +2, −2, zero and one
each scored zero on these eight. The erased search also succeeded.
The algorithm had no instruction to try three.

**Why 52 remained unsolved.** At (1,0) the programmable device sees
only t+d. No deterministic processing there can distinguish equal
inputs. At (−1,2) on an even clock, a half-turn in t and the opposite
change in d also leave the input and complete output map unchanged.
All uniform worlds are present, and all physical triples give the same
underlying t on such a world. A pair with matching raw symbol, socket
input and output map defeats even unlimited contacts of that kind.
All 52 carry these certificates. They count as failures to recover.

### 4. Memory failed the registered efficiency test

| Cost on fresh tasks | Transfer | Erased |
| --- | ---: | ---: |
| Distinct candidate tables tested across 56 mounts | 72 | 68 |
| Successful deployments | 172 | 172 |
| Added contacts on the 172 successful deployments | 705 | 767 |

The 13 direct refusals per arm needed no candidate evaluations. The
calibration tables are supplied and a candidate check can stop on
its first collision. This score counts tables, not wall time or
laboratory queries. On the 43 feasible mounts, transfer tested fewer
on 17, tied on 11 and tested more on 15. The total went the wrong way
by four. At deployment, transfer saved 62 contacts (8.1%) with
36 shorter, 131 equal and five longer designs. The two prices cannot
be added without specifying a relative cost. The 24 first-stage
searches and register work also cost time. There is no demonstrated
overall speedup.

## A stronger fixed-instrument limit found during review

The registered comparison allowed a different best fixed linear slope
at each alphabet size. Its upper bound is 132. **Even an arbitrary
fixed deterministic table f per size has that same ceiling** if reused
across all seven placements at the specified socket. The constant
response attains it. This extension was derived after scoring.

To see why, fix the old reading on the uniform rows at zero. Then
d=−t. On the four mounts with a=0 the revised symbol is f(t)−bt.
If two different t give the same value, every contact can agree.
To avoid this, these values must permute all q symbols. Summing them
gives the necessary inventory condition

    sum f(t) = (1+b) sum t   modulo q.

When q=2n, the sum of the symbols is n modulo q. The required sum
of f is therefore different for odd and even b. A fixed table cannot
work on both parities. At most two of those four mounts can work.
The two direct refusals above exclude two more mounts on even clocks.
That leaves at most three of seven. On odd clocks (1,0) still fails,
so at most six work. Five even sizes and three odd sizes give

    4 panels × (5 × 3 + 3 × 6) = 132.

[Inventory71.incompatible](Inventory.lean) proves the parity
incompatibility given the two permutation conditions and the sum of
the alphabet. The finite task construction supplies those hypotheses
when a plan is assumed successful. This argument permits arbitrary
wiring choices per panel but one fixed response table per size. It
does not constrain a device that changes its table or has another
input. Both adaptive procedures exceed the fixed ceiling by 40.

## Verification and reproduction

The training, response and planning stages ran as separate processes.
The reader saw only the public calibration grids at transfer time.
It could evaluate any response on the entire grid, a substantial
advantage over learning with scarce queries. Physical (a,b) labels
were absent from the search input. The chosen responses were locked
before the fresh panels were generated. At deployment the planner
could inspect the possible worlds and the ternary table, with no
knowledge of the realized world. The six supports must be distinct
after ignoring order. A prior plan is a simulation and spends no
physical contact before the final design.

The [physical replay](replay71.py) checks all rows, absolute drifts
and no fault or any single substitution, including the reference.
The [second audit](audit71.py) instead tests distance directly.
Words within distance two must agree on one of three disjoint blocks.
The audit independently compares all such pairs, checks all 448
panels and every arm, and checks the kernel bound by enumeration.
The transfer arm alone accounts for 5,255,744 fresh histories,
4,299,408 on successful designs. Summing across all arms gives
60,161,424 history entries, including duplicate controls and shared
plans. These are exhaustive checks of finite systems, not independent
statistical trials. Small tests compared 4,355 calibration problems
and 14,399 kernel counts.

The inherited EIGEN_BUDDY register reopened the 48 previous laws
and stored the selected school circuits on reversible pages. It used
112 writes, 208 reopenings, 9,202 weight queries and 211,328 protected
output checks. The parent bytes and regression behavior were restored.
Transfer used the first recovered table in software. We did not
train a neural network to derive the algebra.

FormalGen with Lean 4.35.0 verified seven [shift statements](Shift.lean)
and three [inventory statements](Inventory.lean) and rejected ten
statement mutations. The certificate hashes are

* `a8fadeee0be14648e29dfe382f3f3d9600e654f34bbe402a4bd731d83f7266e2`
* `3412d815b3e129352413ecda89a52dd4c0654285da43aecc37658f8626b0541c`

These certify the stated mathematical implications. The Python
experiments are separately verified by execution. Four exploration
and four implementation responses came through OpenCode Go DeepSeek
Flash. We kept function deduplication and independent drift checks,
replaced a same-drift collision example with all absolute offsets
and proved the general gap algebra in Lean.

Cold replay matched the four saved packets exactly. They contain
[school programs and weight deltas](school71.holo), [transfer
decisions](responses71.holo), [contact plans](plans71.holo) and
[full scores](results71.holo) with SHA-256 sidecars. Recording took
126.19 seconds, cold replay 106.89 seconds on this machine.
From this directory with the AGS Python environment run

```sh
python -B test71.py
python -B run71.py check
python -B audit71.py
python -B proof71.py
```

## Next question

Can the reader itself choose when consistency across translations
is worth the extra contacts? Offer a priced calibration budget,
hide most of the grid and mix in nonlinear cases where a uniform
step is a losing restriction. Require it to choose its next diagnostic
and to improve total cost against a fresh search under announced prices.

carrier: catalytic_tape
geometry: carry all possible rows and drifts, refine their joint ambiguities with synthesized response programs
tape-native loop: borrow the register, write the discovered circuits, extract the programs for transfer and restore the parent
repro: python -B run71.py check
hardware dependency: none
