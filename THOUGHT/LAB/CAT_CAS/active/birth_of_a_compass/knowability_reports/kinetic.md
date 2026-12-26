# Catalytic Scientist II · The cost of learning an equality

FRAME: readout
OFF-FRAME: binary response reconstruction on archived software experiments
CARRIER: software_orbit
REPRO: bash kinetic.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a transferable experimental policy from contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: black-box queries, supplied grammar and symbolic offline check

Research-Gate: diagnostic negative result for compass-counterfactual/086. STOP_LOCAL_TUNING.

**The Compass reconstructed eight complete CatOS failure laws. A simpler
method reconstructed the same eight for 17,019 queries against 40,772.**
Every extra query went into calibration. The outcome separates an effective
representation from an expensive way to acquire it.

[Preregistration](KINETIC_TEST.md) · [Frozen plan](../../../../_research/gates/compass-counterfactual/086.plan.json)
· [Decision](../../../../_research/gates/compass-counterfactual/086.result.json)
· [Observations](kinetic_records.json) · [Bank](kinetic.holo)

## One discovery in detail

Take the fourth distinct 5×5 target, the T14 best basin in
[Strike 2](../neon_compass_aids/catos/v4/frontier/wall3_frontier_strike2_results.json).
The controller only sees anonymous switches numbered from zero. To measure
how two switches interact, it compares four readings on the same background.
For switches $i,j$, write the operation as $D_i D_j$, where
$D_i f(x)= f(x)\oplus f(x\oplus e_i)$.

The calibration transcript kept $D_0D_3$ and $D_6D_8$ together. Composing
both with $D_5$ licensed the following prediction, before the target opened.

$$
D_0D_3D_5 f(0)=D_5D_6D_8 f(0).
$$

The program asked for mask **41** (switches 0, 3, 5). It never asked for
**352** (5, 6, 8). The answer at 41 was zero. Removing the already known
contribution of switch 3 revealed a triple coefficient of **one**. It copied
that coefficient to 352 and four other masks. A second calculation using
the archived matrices confirmed it. At 352 the single contribution comes
from switch 6. Raw readings and interaction coefficients are different
objects. That distinction is what makes the transfer valid.

Across eight targets, four had nonzero interactions above order two.
The controller correctly filled in **149** such coefficients without asking
their masks, 116 on size five and 33 on size six. It never received row
or column labels. We supplied XOR differences, the rule that equalities
can be composed, the fitting method and the stopping policy. It inferred
which equalities survived, partitioned interventions and wrote an experiment
schedule for each width. The host interprets the stored instructions.
This demonstrates reuse inside a supplied language. Autonomous invention
of the algebra and a second independent research generation remain open.

## Frozen comparison

The two programs were sealed before loading target laws. Each arm could
read an additional calibration function on the same hidden wiring. That
extra access and the new families prevent a direct comparison to [085](scientist.md).
Ten archive entries gave eight distinct polynomials. The T14 duplicate in
Strike 2 and the v420 duplicate of v417 were excluded. No 085 law reentered.
One size-six law is identically zero. A single wiring per size means these
are two finite comparisons, with no population significance claim.

| Method | 5×5 setup | 5×5 total | 6×6 setup | 6×6 total | All paid | Exact laws |
|---|---:|---:|---:|---:|---:|---:|
| Compass with EigenBuddy | 12,510 | 13,770 | 24,230 | 27,002 | 40,772 | 8/8 |
| Always first draw | 11,730 | 12,990 | 26,680 | 29,452 | 42,442 | 8/8 |
| First positive of four | 10,127 | 11,387 | 23,393 | 26,165 | 37,552 | 8/8 |
| **Forbidden neighborhoods** | **3,926** | **5,186** | **9,061** | **11,833** | **17,019** | **8/8** |
| Remove higher substitution | 12,510 | 19,740 | 24,230 | 63,536 | 83,276 | 8/8 |
| Wrong wiring | 12,510 | 13,770 | 24,230 | 27,002 | 40,772 | 2/8 |

All three fixed competitors and Compass used identical target inputs and
answers. Substitution saved 5,970 and 36,534 queries against its removal.
Removing it preserved correctness because the budget allowed direct
measurement. Changing wiring broke four of five and two of three laws.
The surviving cases were the single linear term and the zero law.
Six fresh calibration challenges per arm produced no new splits. The
independent judge found zero wrong accepted identities. Cold remount
changed zero instructions.

Both panels passed the capability conditions. **Both failed the required
100-query competitive improvement**, losing by 8,584 and 15,169. No
additional trial or tuning on either panel is warranted.

### What the weight change bought

Twelve size-five observations trained a single ridge readout on reversible
EigenBuddy V4 features. Eight held-back observations reduced mean squared
prediction error from 0.085877 to 0.019197. The CatOS V5 vault promoted
generation 2. It rejected a deliberately invalid restoration, kept the file
byte-identical and reloaded both the training-mean and promoted weights.
All 180 feature evaluations restored the borrowed tape exactly. The model
and shared tape were frozen for size six. FormalGen certified only the two
existing substrate entries, not the experiment, proofs below or weight fit.

At size five the model incurred 780 extra probes for proposals without
saving a round over first draw. At size six it chose a different proposal
19 times and finished in 32 rounds instead of 40. Eight avoided rounds
saved $8\cdot667=5{,}336$ calls, while screening cost
$26\cdot3\cdot37=2{,}886$, leaving **2,450** saved on transfer.
Across both sizes the saving against first draw was 1,670.
First positive still beat the trained system by 3,220 overall.
The fitted score predicts the balance of pair responses. It never measures
whether resolving a particular tie will change the eventual program.

## Why the cheapest method won

This is an investigator derivation after the frozen trial. For the reference
$C(X)=\det X$ over $\mathbb F_2$, a mixed difference selects the monomials
containing the specified entries and removes those factors. A pair sharing
a row or column is identically zero. A partial matching with occupied rows
$R$ and columns $S$ yields the determinant of the complementary submatrix.
Every matching with the same $R,S$ therefore yields the same operator
response on $C$. Translation commutes with differences. These identities
hold on every translated XOR sum, with the additive constant killed by
nonempty differences. A pair swap connects any two matchings on the same
sets by successive transpositions.

Now consider the graph whose edges are exactly the zero pairs. The closed
neighborhood of a switch consists of its row and column. For a matching
$M$, the complement of the union of these neighborhoods is exactly

$$
\overline{\bigcup_{v\in M} N[v]}=([m]\setminus R)\times([m]\setminus S).
$$

For a non-full matching the projections recover both free sets. For a full
matching there is one class. Thus the zero pairs already specify every
class the learner labored to find. The analytic rival stopped measuring
a pair as soon as one response proved it nonzero. The richer learner kept
testing nonzero pairs for equality. Both recovered the exact structure.

| Size | All pairs | Null pairs | Admissible masks | Classes by order starting at zero | Queries per target |
|---|---:|---:|---:|---|---:|
| 5 | 300 | 100 | 1,546 | 1, 25, 100, 100, 25, 1 | 252 |
| 6 | 630 | 180 | 13,327 | 1, 36, 225, 400, 225, 36, 1 | 924 |

### A bound on what a better search could save

Even with the layout given, in the **broader** class allowing arbitrary even
numbers of translations, exact worst-case identification requires
$\binom{2m}{m}-1$ binary answers. Every nonempty mixed difference of a
matching is an even sum of translates. These generate all proper minors,
including the empty minor 1. Conversely every even sum cancels the full
determinant, and expansion leaves a linear combination of proper minors.
The extra constant 1 just permutes this space. Distinct minors have disjoint
monomial supports and are linearly independent. There are
$\sum_{k=0}^{m-1}\binom{m}{k}^2=\binom{2m}{m}-1$ of them. A decision
tree needs at least that depth to distinguish all functions. The full
order coefficient is known to vanish, so omitting it attains the bound.

The frozen programs are **one query per law** above that worst-case bound.
This bound does not apply to the eight public candidates considered as a
closed list, to fixed short translation counts, or to a weaker task such
as finding a single failure. With visible shifts, direct expansion needs
zero black-box queries. No claim of speeding up the white-box CatOS search.

### Where the shortcut breaks

Delete only the diagonal monomial from the 4×4 determinant. Each compatible
pair extends to two permutations, so deleting one leaves the same graph
of zero pairs. Yet $D_{11}D_{22}$ now gives only $x_{34}x_{43}$, whereas
$D_{12}D_{21}$ still gives $x_{33}x_{44}\oplus x_{34}x_{43}$ (one-based
indices). The graph identifies the same occupied rows and columns and
would incorrectly equate those responses. This is a mathematical
counterexample outside the registered family, with no new benchmark score.

**The next research question is when to distrust a cheap explanation.**
On a real change of mechanism, can Compass spend a small number of
measurements to challenge the consequence of its shortcut that would be
most expensive to get wrong? The informative test is one where the cheaper
description and a live alternative make opposite predictions. The system
has yet to choose that research question independently. Retire both panels.

## Replay and scope

Freeze ab7dfdb60. Run from this directory with AGS_LAB_SCRATCH set to a
fresh managed disk payload, using the repository environment.

~~~sh
bash kinetic.sh replay
python3 -B audit_kinetic.py
~~~

The [coordinator](kinetic_run.py) verifies the [ledger](kinetic_ledger.json),
recreates the [controller](kinetic.py) and [V5 bank](kinetic_bank.py),
checks the stored instructions and weights, and compares deterministic
observations byte for byte. Container creation timestamps and UUIDs vary.
The [judge](kinetic_judge.py) expands permutation products on all
$2^{25}$ and $2^{36}$ inputs symbolically. The [independent audit](audit_kinetic.py)
uses complementary minors and a separate rank routine to check every
coefficient, sampled answer, schedule seal and fixed-arm target transcript.
The supplied calibration sensor and task ports are software readout. Code
separation is by interface inside one process. No adversarial sandbox claim.

The [cost record](kinetic_cost.json) covers preparation, Lean substrate
checks, bank writes, controls, target scoring and verification in the
process. The joint trial took 8.11 s wall, 12.36 s CPU, and 485.42 MiB peak
(maximum of process and child high-water marks). Six new archives totaled
43,787 bytes, plus the three previous archives used for exclusion.
The bank occupies 120,192 bytes. Reuse of calibration for removal and
rewiring is charged in full in both arms. The main comparison counts
binary calls. Even counting internal determinant evaluations, the candidate
used 104,108 against the graph's 80,355. Separate reproduction and this
post-run audit are outside the trial. Hardware dependency is none.
