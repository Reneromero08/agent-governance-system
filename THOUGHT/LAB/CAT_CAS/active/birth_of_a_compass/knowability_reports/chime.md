# Chime | When previous experience changes what can be known

FRAME: readout
OFF-FRAME: exact recovery of joint populations from anonymous counters
CARRIER: catalytic_tape
REPRO: python3 -B audit_chime.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating higher order measurements from shared constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software observations, no hardware claim

Research-Gate: diagnostic identifiability theorem and counterfactual lower bounds

[Goal](GROWTH_TEST.md) · [Cold tie](rivet.md) · [Frozen design](CHIME_TEST.md) at c403aa391

**Four installations became exactly solvable only with history.** The
persistent learner recovered 50 of 80 joint populations. Independent
fresh learners recovered 46. On those four, every possible local
experiment leaves two different answers. A planner pooling all the
fresh transcripts also reaches 50. The strongest verified dependency
is **one earlier installation**, and there is a proof that one always
suffices under this interface.

## What the Compass saw

Each anonymous installation holds binary columns on N rows. Read a
column or any tree built with one unnamed binary button and get just
the total number of ones. Its truth table is stable within a family.
There are no supplied constants, row samples, equality checks, answer
keys or controls that expose a single row. The external job is to
reconstruct the histogram of complete row words, including their
multiplicities. When impossible, return two explanations with different
histograms agreeing on all legal experiments.

We supplied the pointwise assumption, stable family handles, all 16
possible button tables, the method of growing a basis, the affine
search and the ordering of the columns. The controller chose which
experiments to retain and perform, inferred the counts and alternatives,
and generated challenges to distinguish rival explanations. Only the
sets of remaining tables crossed between installations in a validated
[.holo packet](chime.holo). Earlier histograms stayed with the auditor.

## A concrete transfer

Installation 9, numbered from zero, has six columns and 32 rows.
Every column counted 16. Combining column zero with itself returned
16. Combining it with column one returned 8. The entire record forced
AND. Later installation 15, in the same family, has five columns,
each counting eight of 16. Every tested intersection of the first
column with another also counted eight. Under AND each column must
therefore be exactly the first one. The only answer is eight 00000
and eight 11111.

A cold rival can explain all answers with the button that copies its
first argument. Every expression then counts eight. It can put seven
rows at each extreme and one each at 00001 and 11110. The earlier
marginal and overlap counts rule out that rival even if the fresh solver
is allowed unlimited adaptive experiments. Deleting 9 removes the
gain at 15. By installation 47 either 9 or 31 suffices. The two OR
cases, 63 and 73, each had three interchangeable prior witnesses.

These four cases were intentionally included as repeated-column stress
tests. Their frequency is not a population estimate. The mixed order
was shuffled once. Intersecting the same records in reverse arrival
would make 48 decisions available at arrival and 50 after pooling.
That reverse count is an evidence audit, not a second online run.

## How a total becomes a measuring instrument

Let f have outputs a,b,c,d on 00,01,10,11 and let
Δ = d − c − b + a. For any two binary columns U,V,

    count(f(U,V)) = aN + (c−a) count(U) + (b−a) count(V)
                    + Δ count(U and V).

For exactly the ten tables using both arguments, Δ is nonzero. Even
XOR, which cannot by itself implement logical AND, reveals an overlap
from three totals. The implementation computes experiment coefficients
by evaluating the two possible child bits directly. This identity
explains why the construction works.

Suppose s different row prefixes are occupied with known masses m.
For a new column V the unknowns are counts z of new ones in these
s groups. A test t supplies one linear equation. Its offset is the
sum of m times t evaluated at new bit zero. Its coefficients are
t at one minus t at zero. Keep the virtual constant and s−1 independent
old programs U on the occupied prefixes. Asking V and f(U,V) gives
coefficient rows 1 and b−a + ΔU. They span all s coordinates.
Retain actual tests on the split population. Together with the old
basis they span both children because taking differences across each
pair of children has full rank. Restriction to occupied children
preserves spanning. Repeat without enumerating all binary words.

For example, on the 40-column XOR installation 56, the first four
rounds required 1, 2, 4 and 5 independent measurements. The recovered
support eventually had eight rows. The full job used 299 readings.
There are over a trillion possible 40-bit words. Sparsity matters.
A fully occupied population can make the work exponential.

**Sharp conditional price.** When just the new column is being
resolved, any experiment on the current prefix has coefficients in
{−1,0,1}. With three groups of mass four, follow any two adaptive
questions at the central allocation (2,2,2). For every one of 729
possible ordered row pairs the checker found a nonzero integer
perturbation in [−2,2] invisible to both questions. Three readings
are sometimes necessary even with the button known. For general s,
every shorter sequence has an integer null direction. Finitely many
coefficient matrices exist, so sufficiently large common masses can
accommodate one such direction per matrix. This is a worst-case
one-column statement. An unrestricted planner seeing future columns
in advance need not follow this order.

## When the instrument is unknown

For each hypothesis solve the counts or discard the inconsistent
hypothesis. A button ignoring one input can only return a constant,
one column or its complement through composition. If two columns are
mixed, aligning their ones and shifting a smallest mixed group by one
row gives different joint answers with identical marginals.

For two surviving explanations put the values of a program on both
populations in one vector. Append a constant coordinate and retain
independent vectors, testing composition in both orders. This suffices
because the pointwise Boolean operation is affine in either argument
when the other is held fixed. Composing two affine combinations expands
into an affine combination of the paired compositions. At closure the
difference of the totals is a linear functional. If it vanishes on the
basis, no tree can separate the rivals. Otherwise try a separating
program. The live run issued 18 such challenges. This is a finite
certificate under the pointwise model.

## Why the transfer stops at one

This is a post-run deduction by the coordinator. It also gives a simpler
direct way to identify the instrument.

1. If at most one column is mixed, marginal totals already determine
   the histogram. Otherwise take a mixed X. Write D = f(X,X). Classify
   each of D, f(X,D), f(D,X) as empty, mixed or full. The pattern
   identifies every two-input table except AND and OR, even against
   rivals that ignore an argument. The two exceptions return three
   mixed results, as do the projections and their negations.
2. For AND or OR, try both orders of a pair of different columns.
   Intersection is below the larger marginal. Union is above the
   smaller one. They cannot coincide. Projection in both orders could
   match the same answer only if it equaled both marginals, which
   forces identical columns. A negated projection first needs every
   marginal to be half by the diagonal test, with the same conclusion.
3. If all columns coincide, projections always explain their totals.
   One other installation with different columns resolves the ambiguity.
   If none exists, the same projection fits all installations. A true
   button ignoring an input leaves the marginal ambiguity even if the
   exact table is disclosed. No history on different populations can
   remove it.

[Independent audit](chime_limit.py) enumerated paired two-variable
truth masks to closure for all 150 ordered pairs of a genuinely
two-input button and a different rival. It checked the vertices of
the normalized two-population constraints over exact rationals.
Every feasible pair required identical columns on the first side.
Only AND and OR allowed a mixed common column. The
[82 vertices](chime_limit.json) and profile classification support the
same limit. [FormalGen](chime_proof.py) rejected a weakened conclusion
and verified [five Lean lemmas](Chime.lean) on profiles, interaction,
coefficients and counts. The experimental programs, full affine closure
argument and transfer proof are separate from these lemmas.

## Checks and costs

|Policy|Exact at arrival|Calls|Returned bits|Executed row nodes|Inference CPU s|
|---|---:|---:|---:|---:|---:|
|Persistent|50|4903|28404|487116|0.153|
|Fresh|46|5162|29770|505568|0.191|
|Known button|50|4746|27596|477752|0.135|

Every other answer was certified ambiguous. The 30 remaining pages
belonged to the six buttons ignoring an argument. Pooling the fresh
records reproduced each live survivor set on the same prefix. The
probe logs differed on 62 pages. A deliberately broken link between
installations 0 and 1 left no common button. Each probe paid for all
tree nodes on all rows. The counter returned through an XOR byte
verified restored. The packet grew from 1,544 to 24,565 bytes including
its history. Census and setup took 0.243 CPU s, independent checking
0.086, packets 0.075, pooling 0.005 and archive 0.008. Peak process RSS
was 420,704 KiB on recording. These are descriptive figures on one
fixed stream. No speed claim.

The exhaustive two-column census covered all 320 three-row worlds.
The full legal language forced the correct button in 292 and a unique
histogram in 268. The checker matched all survivors and answers.
On the six-column even parity cases, dropping any input leaves an
identical odd parity rival. All ten interactive buttons generated a
probe using all six inputs. A direct planner can also do this. Probe
length does not measure causal depth.

[Controller](chime.py) · [Driver](audit_chime.py) · [Checker](chime_check.py)
at fa50f10f0 · [Ledger](chime_stream.json)

```sh
python3 -B -W error audit_chime.py check
python3 -B -W error chime_limit.py check
"$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B chime_proof.py
```

**Decision.** Stop this diagnostic. A shared binary button can make
knowledge transferable but cannot force sustained accumulation here.
The next mechanism should allow an inferred operation to become an
input to learning another unknown operation. Require substitutes and
a pooled solver to compete and charge every calibration.
