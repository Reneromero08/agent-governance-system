# Shoal | When a local mystery already has a global answer

FRAME: readout
OFF-FRAME: counting hidden stations through path coincidences
CARRIER: catalytic_tape
REPRO: python3 -B audit_shoal.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, operating on a learned geometry of possible measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite path banks, no hardware claim

Research-Gate: diagnostic exact identification, structural synthesis and counterexamples

[Goal](GROWTH_TEST.md) · [Protocol](SHOAL_TEST.md) 80ee9fe06 · [Locked source](audit_shoal.py) 912483b33 · [Ledger](shoal_stream.jsonl) · [Totals](shoal_summary.json) · [Memory](shoal.holo)

**The Compass built a three-way test that separated two networks with
identical returns at every time. It also spent 47.35% of all launches
resolving ambiguities that disappeared when the evidence was combined.**
The first finding came from the frozen learner. The second came from
independent post-run reasoning. The Compass has yet to make that
correction itself.

## What one observer could learn

[KBQA's two cubic networks](../../../../_refactor/handoffs/KBQA-20261221185432.md)
have the same return sequence. We reconstructed both adjacency matrices
and checked the exact orthogonal conjugacy fixing the listener. Give
each root port its two nonreturning two-hop routes. The added instrument
can compare destinations across ports and report only the total number
of matching tuples. It has no station names or persistent marker. This
is additional sensing power beyond waiting for echoes.

Call the three sets of endpoints A, B and C. Every pair has one endpoint
in common on both graphs. Those three matches could all refer to one
station, or to three distinct stations. The learner added a comparison
of all three. The totals were 1 and 0. Its generated expression was

    distinct endpoints = 6 − 1 − 1 − 1 + triple contact.

It answered four and three. Each instance used 20 tuples, 48 path
launches, 96 hops and 28 comparisons. All four aggregate readings on
each record have opposite-answer witnesses if individually omitted
under the general source contract. A promise of just these two graphs
would make the triple alone sufficient.

[The separate marker experiment](../../../../_refactor/handoffs/KBQA-20261221190452.md)
gets a third moment from two hits on one retained marker. Our result
uses direct simultaneous comparisons across named sources. The two
interfaces have different prices and observables.

## What the learner changed

The [observer](shoal.py) starts with named sources and a join operation
on programs with disjoint leaves. A join requires equal endpoints.
The input objective specifies the contribution of one station as a
function of its source memberships. Challenge the current sum on
hypothetical membership patterns. A missed pattern generates a join
that changes that case while preserving every smaller tested case.
Fit the remaining error and repeat. This constructs a basis of
measurements and their signed weights. The resulting coefficients
agree with inclusion-exclusion for union, and its analogues for
exactly two memberships and odd membership.

The observer turns the same procedure on its own uncertainty. It
compiles predictors of each possible exclusive membership count.
It substitutes a variable for an unknown contact, then intersects the
integer bounds imposed by nonnegative counts. A singleton interval
allows inference. With competing values it selects a ready question by
unresolved dependent terms per tuple. After each answer it recomputes
which questions remain open. Programs and projection rules survived
16 archive updates. The final .holo is 97,905 bytes.

We supplied the path and equality primitives, hypothetical membership
types, additive model, challenge order, residual compiler, local
nonnegativity test, priority function and three external objectives.
The learner chose failed cases, join trees, signed corrections, derived
rules and actual queries. The joins compile to a flat path comparison.
A detector for its own mistaken locality assumption was absent.

## The sharp order of contact

Suppose every source reaches d distinct stations. Consider k sources
with all proper, nonempty intersection sizes known. If two explanations
differ by z in the k-way intersection, subtraction of the two containment
tables forces the change on each exact nonempty membership T to be

    change(T) = (−1)^(k−|T|) z.

Start with the full set and subtract larger exact types from each known
intersection in descending order. The alternating signs follow by
cancellation. Each source belongs to 2^(k−2) types of each sign.
Nonnegativity therefore requires **d ≥ 2^(k−2)** if z is nonzero.

This is sharp. Create one station for each nonempty even subset in
one world and each odd subset in the other. Every proper nonempty
intersection agrees. Union size differs by one. Each source has
2^(k−2) endpoints. Pad with identical private stations for larger d,
and give all extra sources disjoint endpoints. Then *every other*
contact agrees, including larger contacts. The executable witnesses
check orders 2 through 8, with raw tuple enumeration through 4.

Consequently for m ≥ 2 and d ≥ 1 the largest contact order required
in the worst case for union is min(m, 2 + floor(log₂ d)). Every
individual subset of size 2 through that threshold is indispensable
to a fixed universal nonadaptive list. Larger intersections follow
inductively. This theorem is for arbitrary finite source sets of the
stated size. It does not assume every such system embeds in a cubic
network. I derived the general bound. The learner did not receive it.

## Frozen census and prices

| Jobs | Correct | Pair-only unresolved | Paid readings | Launches |
|---|---:|---:|---:|---:|
| Board pair | 2/2 | 2 | 8 | 96 |
| All 3- and 4-source histograms at d=2 | 155/155 | 47 | 956 | 8,832 |
| Fresh union | 90/90 | 40 | 1,953 | 657,549 |
| Fresh exactly two | 30/30 | 24 | 916 | 566,775 |
| Fresh odd membership | 30/30 | 24 | 889 | 571,694 |

The [grader](shoal_check.py) checked every answer against actual
memberships. Pair-only refusals belong to this local policy. They do
not all establish information-theoretic impossibility. Of 4,722 paid
readings, 1,044 had a certified alternative changing that reading alone
and changing the answer. On 29 jobs every paid reading passed this test.

Live totals were 547,476 tuples, 1,804,946 launches, 3,609,892 hops,
1,257,470 equality comparisons, 29,397 request and 12,185 reply bits.
Each returned aggregate restored a nonzero borrowed byte. We charge a
source mask and a fixed-width response, excluding protocol framing.
There were 10,709 free deductions in the sensor model. Computing them
cost 287,017 constraint checks. Acquiring all nonsingleton contacts
would cost 1,778,383,426 launches algebraically. The strong direct
control obtained **identical paid queries** via explicit coefficients
and independent descending counts. It ties the external bill.

Persistent synthesis performed 87,847 hypothetical challenges and 3,025
join proposals. Starting over on every job required 3,490,792 and
135,793. Cold replay used the same receipts and reproduced every choice
and answer. The verified irreplaceable learning chain is zero. Reversing
priority changed order on all 307 jobs but preserved the paid set on
every one. Local bounds depend on the proper subcontacts alone. Once
those are fixed, any legal schedule driven by these bounds faces the
same ambiguity. **Scheduling alone cannot fix this failure.**

Record CPU was 11.80 seconds including verification. Live 1.33 seconds,
archive 0.58, cold 8.05, controls 1.38, direct 0.36. Cold and controls
replayed answers. Direct used set intersection and the live service
enumerated tuples. Timings are not matched speed comparisons. Peak
46,952 KiB, 1,230,981 cumulative archive bytes. A first attempt stopped
because archive transitions used job numbers instead of contiguous
update numbers. The corrected source above changed only that index
before the completed census. No selection or cases changed.

## The hidden failure and its independent check

All 61 four-way readings occurred on 15 jobs. They cost 854,680 launches.
Remove them **together**. Keep only paid pair and triple readings and
the public source sizes. For each affected job there is exactly one
compatible endpoint histogram up to station names.

* [Source extension](shoal_global.py) adds one source at a time, enumerating
  how many existing stations of each type it touches and how many are new.
  It prunes only on failed counts and insufficient remaining capacity.
* [Independent inversion](shoal_verify.py) assigns intersections in
  containment order and prunes negative exclusive counts. It also checks
  both enumerators on the 16 and 139 unconstrained small histograms and
  on parity controls with exactly two completions at orders 2 through 5.

[Deletion evidence](shoal_global.json) covers the entire fourth order.
The original schedules had already received the retained readings before
their first four-way purchase. An ideal check would leave 950,266
launches on this record, before charging the additional inference.
This is a retrospective certificate. No new policy was deployed.

## Handoff

Stop this panel. A consequential next question is whether one learner
can use disagreement between local and joint predictions to generate a
larger consistency check, price it against another reading and transfer
it to unseen systems. Include cases where joint ambiguity survives.
Do not supply the switch or grade reuse by changed order alone.

From this directory replay with Python 3 and assertions enabled.

```sh
python3 -B -W error audit_shoal.py check
python3 -B -W error shoal_global.py check
python3 -B -W error shoal_verify.py
```
