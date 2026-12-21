# What a source forces the receiver to forget

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_residual.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning a failed transfer into new source measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim

Research-Gate: diagnostic finite synthesis, exact counterexamples and a stronger prior

[Protocol](RESIDUAL_TEST.md) e26381e82 · [Learner](residual.py) and
[verifier](audit_residual.py) 6f6a63932 · [Stream](residual_stream.jsonl)
· [Post-score controls](residual_limits.py) · [Persistent objective](GROWTH_TEST.md).
Run `python3 -B audit_residual.py check` and `python3 -B residual_limits.py`
here. The first replays the scored stream byte for byte. The second
checks the inferred obstruction and the prior-only explanation.

One persistent learner lost the first handoff, paid for one additional
source reading and synthesized a different five-question intervention
from [the one I designed](bundle.md). It kept that diagnosis without
another update through 64 letters. It missed 702 solvable layouts.
All 702 misses have a common cause. The learner chose which worlds to
leave indistinguishable before checking which worlds the source itself
already makes indistinguishable.

## What actually changed

A letter pair ab in sorted order can be reversed. Reversing several
cells at once is one reading. In this software family the exponent of
the ratio to the reference is the sum of the reversed entries

    x(ab) = c + d(a) − d(b) mod m,   c ∈ {0, m/2},   d(0) = 0.

Only the verifier gets this law. At receiver slot j multiply the
weight of letter a by exp(2πi j p(a)/m). Swapping neighboring slots
then adds (Bp)(ab) = p(a) − p(b) to the contrast. The two routes
cancel at a half turn, so the transmitted p has to avoid that value
on every pair. The order of receiver cells can be unknown.

The first model allowed just Bv for arbitrary relative v. On source
01 02 03 04 05 12, the first five singleton answers were all 3.
The program (0,3,3,3,3,3) failed. The extra answer on 12 was 3
where the model predicted 0. The learner subtracted the unique Bv
fitting the five basis entries. It transported the remaining half
turn to the other nonbasis entries by permuting letters while
preserving that basis. It stored a fraction of a turn, extending
to new sizes by the same operation. It now allowed Bv and r+Bv,
where r is that normalized record. It chose these five questions.

    01    02    04    (03 and 05)    (03 and 12)

The base program was (0,0,1,1,2,2). The earlier hand construction
used 01, 02, 03, (04 and 12), (05 and 12). Both meet the proven
minimum for this layout. The learner got no worked example of
composition, graph coloring or hidden sign equation. I supplied
the device, the initial model, normalization, transport assumption,
one slot for a new class, the inverse design algorithm below, and
the initial obstruction. The learner instantiated them from readings.
The stream shows **one update**, with many uses. It supplies no second
independent change of learning strategy.

## Inverse design and its limit

For a new representative z = r + Bt, seek a base program p safe on
both 0 and z. Choose a matrix Q of source subset readings satisfying

    Qz = 0,             QB invertible on relative phases.

Then x is Bv or z+Bv. In either world the answers y recover
v = (QB)⁻¹ y. Sending p−v works in both. The verifier independently
rebuilds the device contrasts, checks the two representatives and the
inverse, and checks actual receiver slots for every sent program.
The certificate covers each translate conditional on these two classes.
At 64 letters this means 2 × 64^63 possible contexts per certified
layout by algebra. Only eight contexts were sampled there.

The order k of r limits the search. As kr = 0, multiplying Qz = 0
by k implies QB(kt) = 0 and hence kt = 0. There are only k choices
per coordinate here. Any minimal nonempty zero-sum subset of entries
of z has size at most k since its partial sums before the last entry
are distinct in a group of size k. Longer zero-sum questions decompose
into smaller ones. This justifies the span calculation. Greedy unit
pivots over composite moduli need not find every invertible basis.
Here the learned order was two. The learner tested single reversals
and pairs, with 2,849 partial assignment attempts across seven cached
alignments and 56,260 candidate questions across the full stream.

**The missing condition applies beyond this phase law.** Let S be
everything the source could measure. Every implemented transcript
factors through S. Therefore each class of worlds identical under S
must stay together in the transcript. Each transcript class must have
a common successful action. A valid compression has to satisfy both
conditions simultaneously. With unlimited measurements on a finite
source the common-action test on each S class is also sufficient.
With a budget, realizing such a partition is an additional problem.

Here, if a relative shift u satisfies S(r+Bu)=0, every legal Q
also kills r+Bu. Subtract Q(r+Bt)=0 and invert QB. This forces
**t = u**. Trying more questions for a different t can never help.
A connected graph forces such a shift exactly when bipartite. Along
each source edge the two sign explanations then differ by a half
turn between endpoints. An odd cycle prevents consistency. In the
bipartite case the negative-sign receiver needs all phases distinct.
Each antipodal pair has to cross the two sides for the positive-sign
receiver to avoid cancellation. Equal side sizes are necessary and
sufficient. Numbering vertices independently on each side from zero
gives the common program at the zero transcript.

## Every refusal explained after scoring

| Six letters, six edges | Layouts | Hit | Withheld |
|---|---:|---:|---:|
| No forced shift, direct solution exists | 2,460 | 2,460 | 0 |
| No forced shift, composition essential | 60 | 60 | 0 |
| Forced balanced split matching chosen alignment | 78 | 78 | 0 |
| Forced balanced split differing from chosen alignment | 702 | 0 | 702 |
| Forced unbalanced split, impossible | 360 | 0 | 360 |
| Total | 3,660 | 2,598 | 1,062 |

One sampled context per connected labeled layout. All 2,598 issued
plans have the two-class certificate. A direct-only version keeping
the frozen alignment can certify 564. There are 3,240 layouts with
a direct solution if one may choose the alignment. Composition was
genuinely necessary on just 60 in this census. The earlier analytic
construction would cover all 3,300 feasible cases.

On 01 02 03 14 15 24, positive sign and zero offsets agree on all
source ratios with negative sign and offsets (0,3,3,3,0,0). All
7,776 normalized programs were checked, with 48 common successes.
The frozen learner refused. On 01 02 03 04 15 25 use (0,3,3,3,3,0)
instead. There are zero common successes. The first gap is in the
compiler and the second in the instrument. Neither is repaired by
collecting more ratios on the same source.

For the original six-letter layout the separate exhaustive replay
passed all 15,552 settings in 7,776 transcript pairs. On eight
relabeled hub layouts each at 8, 10, 16, 32 and 64 letters the
persistent learner passed 40/40 against 17/40 with diagnosis erased.
Both final returns to the original layout passed. The larger tests
reuse the same device law and graph shape. Outside that law, add
4 to the hidden contrast of absent pair 13 on the zero record.
The source sees no change. With the transmitted program the receiver
gets 4+0−1 = 3 on that pair and cancels.

## What the failure taught, and what a prior can replace

The stronger control assumes each normalized class separately respects
every permutation of the noncentral letters. Their unordered pairs
form a single orbit. Reversing a pair negates its value, so its value
must equal its negative. Only zero and a half turn survive. Enumerating
all six seed values confirms this. Preloading both possibilities would
also succeed on the first case and reproduce every subsequent question,
refusal and transmitted program. The failure selected the second class
under a strong bias. This experiment cannot establish that a failure
is necessary or that the bias itself was learned. Close this mechanism
as evidence for autonomous recursive expansion.

## Cost and replay

| Strategy | Hits / 3,703 | Miss | Withheld | Source reads | Source slots | Receiver slots | Expanded receiver terms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Persistent | 2,640 | 1 | 1,062 | 17,709 | 288,668 | 121,310 | 2,828,020 |
| Erase diagnosis | 1,826 | 1,877 | 0 | 23,018 | 352,376 | 153,170 | 3,019,180 |

Each source read includes 2m slots, including one reference per
encounter even on refusal. Each issued program uses m exponents and
one receiver lap over m(m−1) slots. Expanded cost charges m terms per
mixed slot. These are forward symbolic charges, with no physical undo
performed. A reversible replay doubling each forward application would
double those slot and term charges. Internal assertion replays and
independent verification are included in aggregate runtime. On just
the 2,641 attempted cases the learner hit 2,640 against 1,305, using
16,647 source reads against 16,646 and equal receiver costs. The single
extra read came after the loss. The savings in the full table come
from declining cases.

The two scored arms, census classification, certificates and exhaustive
check together took 2.78 s elapsed and 2.45 s CPU to record, then
2.19 s elapsed and 2.18 s CPU to replay. Process high-water RSS was
420,704 and 40,628 KiB respectively. No per-arm speed or memory claim.
The post-score script separately verifies the stronger prior, the
forced shifts, both witnesses and costs. No rescoring repaired a loss.

The open question is whether the learner can infer constraints on its
own explanations from the entire available instrument before trying
a particular experiment, including cases where permutation symmetry
does not predict the answer. A test should require a later discovery
that depends causally on the first and survives a prior-only control.
