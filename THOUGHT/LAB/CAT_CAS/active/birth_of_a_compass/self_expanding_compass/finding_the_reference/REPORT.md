# Reader 75 · Finding a reference without being told where it is

FRAME: bridge
CONSTRUCTION INPUTS: anonymous equality data, one aligned slice, local gate calibration and tiny labelled comparisons
VERIFICATION INPUTS: sealed wiring, concealed translations, original tables, absolute words and one output substitution
CARRIER: catalytic_tape
REPRO: python -B run75.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a reference frame and lift a reduced distance certificate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic transducers, supplied construction language and a reversible weight register

**The reader learned to identify which sites move together without
knowing their names, order or origin.** It recovered every class on
213 fresh panels. On 96 panels two different four-site groups were
available. Both worked on every one. Recovering the original gauge
was unnecessary.

With the rule fixed, I changed clocks to the 384 signed symmetries
of a four-dimensional cube. The decomposition still worked. I also
predicted one way to break it that no commutative clock could detect.
The [observed collisions](witness75.json) matched that prediction in
all four designs. The follow-up [reset test](Reset.lean) turns a pair
of rival laws into an experiment even with unreadable symbols.

## What we supplied and what it learned

[Reader 74](../learning_which_failures_to_reuse/FACTORING.md) used
ordered rows and four visible fixed locations. I removed those labels,
randomized site offsets and permuted every column's alphabet separately.
The allowed service supplies one complete turn of one pattern and
one arbitrarily shifted row of each other pattern. The rows arrive
shuffled. After choosing a site the receiver can request one row per
pattern with that site showing the same symbol. This last query is an
extra measurement. It returns a family of possibilities together.

The [reader](reader75.py) saw 144 labelled column pairs on clocks
3, 4 and 5. It chose the only zero-error relation among six. The five
other rules made 63, 65, 72, 72 and 52 training errors. On 15 tiny
binary examples it inferred how many additional differences protect
against one substituted output. For zero, one or two raw differences
it recovered **three, two and one**. Those four choices were stored
in reversible weight pages. At test time the receiver grouped the
sites, chose a reference, identified the remaining sites and selected
input orders by local equality tests. It never received a repair score.

I supplied the candidate relations, threshold language, calibration
interface, graph construction and sufficient local test. The receiver
does not independently invent the mathematics or choose its own
learning objective. The old memory ranking was reopened for retention
and did not make these decisions.

## Invariant 1 · Equalities determine the reference classes

Imagine two columns with different printed symbols.

    site i     A B C D A
    site j     7 2 9 1 7
    site k     7 2 9 1 2

The first four rows alone cannot tell the three apart after arbitrary
renaming. The fifth matches the first row for i and j, and the second
for k. The useful object is the partition of rows, independent of the
names given to its classes.

Here is why one extra row per pattern is enough. Write products in
order, with an ordinary clock using addition. At a site the observed
quantity before relabelling is xᵢ h. Let b be the pattern seen through
a full turn. In its own alphabet, site i maps a turn s to fᵢ(s) by
encoding bᵢ s. Every fᵢ is one-to-one. For a row of pattern x at
unknown h, the matching row of the complete turn at site i has index

    sᵢ = (bᵢ⁻¹ xᵢ) h.

Thus sᵢ = sⱼ exactly when bᵢ⁻¹ xᵢ = bⱼ⁻¹ xⱼ. Right cancellation
removes h. A changed relative displacement fails for **every** choice
of h. No estimate of phase and no row index from the generator is
needed. This is the [one_row lemma](Reference.lean).

With M patterns and q shifts we need q + M − 1 row observations for
the partition. Missing an entire pattern can hide the only distinction.
Changing a single calibration symbol can split a genuine class. The
guarantee covers a substitution after encoding, not a faulty teacher.

## Invariant 2 · A choice of origin need not be unique

For any four-site class choose a site a in it. Change coordinates
separately for each pattern.

    x'ᵢ = xᵢ xₐ⁻¹         h' = xₐ h         r' = h' d

Every raw value remains x'ᵢ r' = xᵢ h d. The four reference entries
of x' are constant across patterns. The new origin may vary with the
pattern. Two valid slices can look different. The [change_origin
lemma](Reference.lean) uses associativity and cancellation without
assuming that multiplication commutes.

If r' changes, the four raw reference sites differ. If r' agrees but
h' changes, each of three revised reference contacts distinguishes
the two worlds. At equal r' and h' only the pattern contributes.
Translation covariance lets one aligned slice compute all those
distances. Full minimum distance is exactly the smaller of three and
the minimum distance between normalized patterns with local checks
attached. Distinct hidden shifts at one fixed r' attain three.

## Invariant 3 · Construct a code from a graph

A site that can change alone needs at least two local checks. For two
changed sites it suffices to have a check that sees exactly one. Give each
site a different pair of checks. Use **checks as vertices and sites
as edges**. A vertex can read three inputs. For n residual sites set

    k = ceil(2n / 3).

For n ≥ 5, take a cycle of k vertices and add n − k disjoint chords
from i to i + floor(k/2), starting at i = 0. Every check touches two
or three sites. Pad a two-site check with a reference site. For n = 4,
use a triangle plus a fourth site touching all three checks. This
recovers the previous four-site design. No complete wiring search
is involved.

At each check, test all six input orders on distinct projected
triples from the slice. An order is sufficient if changing one input
always changes the answer on these projections. One raw change then
produces at least two extra differences. For two raw changes,
distinct incident sets supply a check seeing exactly one. The count
2n ≤ 3k is tight for the separated job when all n sites can change
individually. Tied or otherwise constrained motifs need not require
this budget. This is not a lower bound on arbitrary mixed sensors.

## Frozen comparison

The [protocol](protocol.md) and receiver were committed in
`e97ab2a1d`. The [rule](rule75.holo), [plans](plans75.holo) and
[scores](scores75.holo) were sealed in order. A second process
reproduced all three byte for byte. The other five relations
recovered the whole partition on 0, 0, 2, 0 and 0 test panels.
An independent scrambling of rows and symbols preserved every
learned partition.

| Gate and width | Panels | Valid primary | Fixed order | Second frame also valid |
|---|---:|---:|---:|---:|
| Unit in each input, 4–12 | 96 | 96 | 96 | 48/48 |
| Random covariant, 4–12 | 96 | 96 | 33 | 48/48 |
| Unit in each input, 24–384 | 15 | 15 | 15 | No ties |
| First input only | 6 | 0 | 0 | No ties |

All six one-input controls were declined. There were no invalid
acceptances. The fixed-order comparison uses the same recovered
roles and wiring, without paying for six local orders. There is no
advantage on gates already sensitive in every argument. The random
panels tested here do not prove that all gates admit a working order.

The [grader](score75.py) reconstructed all absolute words for 455,544
primary and 172,368 alternate-frame worlds on the small positive
panels. Any two words at distance at most two must agree on a whole
one of three disjoint coordinate blocks. The grader checked all such
pairs. On the 15 larger panels spanning 4,380,901 worlds it used the
factorization and the exact reduced distance instead. There was no
literal expansion of those worlds or enumeration of corrupted words.

| Primary observations | First sample | Aligned slice | Local gate symbols | Clock calibration |
|---|---:|---:|---:|---:|
| Unit, small | 2,184 | 888 | 11,358 | 2,784 |
| Random | 2,184 | 888 | 11,436 | 2,784 |
| Scale | 2,847 | 2,247 | 35,712 | 1,230 |
| One input | 111 | 69 | 780 | 96 |

Additional alternate frames used 672 more rows and 10,440 more
local symbols. The relabelling control reuses the same raw rows.
At 384 residual sites and q = 64 there are 385 patterns. The reader
used 448 + 385 = **833 rows** compared with 24,640 to list the full
family, with 6,144 local symbols and 128 calibration symbols. The
output uses 256 local triples and three reference triples plus the
388 raw sites. Row count alone is not time or total work.

## Transfer to the tesseract group

I committed [the prediction](transfer.md) at `78253f9e0` after
the cyclic results and before the transfer. The number 384 has two
separate uses here. The scale study chose a width. The transfer uses
a **group** of 4! axis orders times 16 sign choices acting on the
16 vertices. This is a different task from the original four-port
game. It tests order of operations and does not identify a universal
shape for knowledge.

The [transfer](hypercube75.py) reuses the four fitted bytes and
unchanged receiver. It has no group table or new training inside the
receiver. I supplied a right-equivariant ternary F(a b⁻¹)c for a
permutation F. Each revised reference reads (t d)t, with t the
ternary address and d drift. At fixed normalized background, t d
is constant at this contact, and multiplying by t is injective.
Three panels with 4, 8 and 12 residual sites yielded four valid
designs because one had two eligible references. Each had minimum
distance three by the checked factorization. Their three underlying
families represent 3,538,944 worlds, with the tied family counted once.

**A failure predicted before testing.** Reverse one product on just
one reference to (d t)t. This change is invisible on commutative
clocks. Let u be a cycle of axes 1,2,3 and c the swap of axes 1,2.
Compare inputs (identity,c) and (u,u⁻¹c). Both have t d = c.
The correct reference gives c and c u. The reversed one gives c
twice because c⁻¹ u c = u². Every other reference still distinguishes
the two worlds. That leaves two differences and a real ambiguity
under one error. All four [witness pairs](witness75.json) have
distance three before reversal and two after it.

On the first panel the three reference outputs became (96,361,32)
and (96,211,224). Receiving (96,211,32) permits either explanation.
All the other readings agree. The symbols are opaque labels.

After scoring I checked the products independently as permutations
of vertices. The [checker](vertices75.py) reconstructed the words,
verified all 147,456 products and checked all eight order assignments.
If a calibrator can set the two inputs above, one equality comparison
per contact identifies the order even under a fixed unknown relabelling.
One uncalibrated reading cannot distinguish the two models with an
arbitrary unknown alphabet. This diagnostic requires additional control
of t and d. It is not a feature of the frozen reader.


## Invariant 4 · Replay a prediction as a command

The collision requires a particular conjugacy. Identifying the order of
operations is simpler. I derived this after the signed-axis test. It is
a separate instrument with additional controls. It does not change the
frozen outcomes.

Let F and G be proposed laws. A common section is a setting R(y)
with F(R(y)) = G(R(y)) = y. For any challenge x, take readings at

    x            R(F(x))            R(G(x))

If the predictions differ, the first reading matches precisely the
replay of the true law, assuming one law is correct. If they agree,
all three readings agree and we should withhold judgment. The output
alphabet need only be fixed and injective within this experiment.
If we already know the predictions differ, we can omit the last
setting. Two readings suffice. No symbol needs to be decoded.

Consequently, given a common section, **two laws have the same
equality partition on all inputs exactly when they are equal**.
The [Lean proof](Reset.lean) permits independent output alphabets.
Without a common section that conclusion can fail. Permuting the
three outputs of the identity map preserves the partition.

The [procedure](probe75.py) takes laws as words in input operations.
It looks for a port used exactly once in each law. It sets every
other port to the identity and passes the predicted word through
this one port. This is a sufficient recipe. It declines if it finds
no such port. It needs a way to compose input commands and issue the
identity. It never needs the hidden multiplication table.

For aba and baa the single-use port is b. The generated settings are

    (a,b)          (identity,aba)          (identity,baa)

The predictions coincide exactly when ab = ba by right cancellation.
The unknown commands need no special cycle or swap. On every one of
the 147,456 ordered pairs of signed-axis commands, I checked the
same compiled probe under both possible laws. **139,776** pairs
separated the orders and **7,680** gave a justified abstention. No
wrong identifications occurred. These counts describe one finite
group, not independent trials. They test detection of order. A
noncommuting pair need not break the code's minimum distance.

For a separate end-to-end check I gave the procedure four opaque
buttons, a sign flip and three adjacent swaps, in a fixed order.
The first pair commuted. The second pair sufficed on all eight
wiring assignments, at six settings per contact including the
first attempt. An alphabet mapping all outputs to a single label
concealed the difference. This test presumes clean calibration.
It does not identify arbitrary laws from passive data.

## Reproduction and scope

Four reversible EIGEN_BUDDY writes installed the selected program.
The retention and installation checks used 30 page reads, 1,480
weight queries and 30,480 protected readings, including repeats.
The parent bytes and its behavioral check were restored. The cyclic
run took 71.31 seconds to record and 109.99 seconds to check here.
The signed-axis transfer used the recovered bytes without refitting.

[FormalGen](proof75.py) and Lean 4.35.0 verified six locked statements
in [Reference.lean](Reference.lean) and three in [Reset.lean](Reset.lean).
The statement locks rejected all nine corresponding edits. Five proofs
use no axioms. The certificates cover those statements. The physical
assumptions, Python generators and numerical counts require separate
checks.

I used `/delegate` with `opencode-go/deepseek-v4.1-flash` for four
explorations, four implementation proposals and three reviews. I chose
the protocols and derived the transfer prediction and the reset test.
I corrected three points in the proposals. A complete reference turn
prevents accidental matches on a displaced pattern. Chords must avoid
the cycle edges. Tied references can solve the same task while giving
different normalized slices.

Run here with AGS Python, Lean 4.35.0 and managed disk-backed scratch.

```sh
python -B tests75.py
python -B run75.py check
python -B audit75.py
python -B proof75.py
python -B hypercube75.py check
python -B vertices75.py
python -B probe75.py
```

**Next question.** Can the Compass infer rival laws and discover a
shared reset from experience when we supply neither the candidates
nor the single-use port rule? A useful test would include instruments
where no permitted intervention distinguishes the laws and reward
a correct refusal there. Charge for every setting and every reset.

carrier: catalytic_tape
geometry: factor out co-moving coordinates and synthesize local checks from pair distinctions
tape-native loop: reopen inherited pages, install inferred relations and quotas, recover from weight deltas and restore
repro: python -B run75.py check
hardware dependency: none
