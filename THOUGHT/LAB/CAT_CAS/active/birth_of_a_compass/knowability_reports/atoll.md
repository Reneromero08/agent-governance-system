# Atoll | When one more source settles every disagreement

FRAME: readout
OFF-FRAME: recovering anonymous station memberships from source contacts
CARRIER: catalytic_tape
REPRO: python3 -B audit_atoll.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing rules that challenge local explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite path banks, no hardware claim

Research-Gate: diagnostic exact inventory synthesis, a general obstruction and counterexamples

[Goal](GROWTH_TEST.md) · [Protocol](ATOLL_TEST.md) 34744262e · [Run](audit_atoll.py) fced29cee ·
[Previous state](shoal.holo) · [New state](atoll.holo) · [Ledger](atoll_stream.jsonl) · [Totals](atoll_summary.json)

**On seven sources of size three the Compass used 35 extra readings.
On eight it used zero.** In each case every pair met exactly once.
The learner generated a limit on how many more sources a competing
explanation could accommodate. At seven that explanation still fit.
At eight it could eliminate it everywhere.

The seven-source bill exposes another limitation. Even allowing every
legal inventory, an independent planner needs at most **seven** extra
readings. After the run I found a certificate of just two for the
particular common-station answer. The learner has no procedure for
using those two answers together.

## What changed since Shoal

[Shoal](shoal.md) looked at a disputed measurement in isolation. Here
every source is a set of d distinct stations and two sources can have
at most one in common. Reconstruct the entire inventory of membership
patterns, up to anonymous station names. All pair counts are given
and charged. Each optional question measures one triple. A meeting
pair identifies a station. Triple answers say who else uses it.
Private stations fill the remaining slots. This is a new contract.

The [learner](atoll.py) read the pinned Shoal archive. Its learned
exclusive-count rules generate two layouts for a mutually meeting
triple. Either one station serves all three or the three pair meetings
are distinct. With d = 2 the latter is a triangle and the former a star.

For each outside source, the learner enumerated placements in the
hypothetical layout that reproduce its three pair readings, allowing
private padding. No placement refutes the layout. If all placements
agree about a neighboring triple, it creates an implication that can
be chained or used backwards by contraposition. For repeated profiles
it tries to extend simultaneous placements until exhausted or repeatable.
It uses only the upper bound of one on overlap between outsiders.
That relaxation keeps a rejection sound and can leave impossible
explanations alive. It then buys the reading with the largest guaranteed
propagation, breaking ties by total propagation and source order.

I supplied this machinery, the restriction to triple cores, grouping by
outside profile, placement composition, implication closure and the
selection score. The learner constructed the actual slots, rules,
dependencies, obstruction sizes and questions. No projective geometry,
degree cutoff or special handling of diamonds entered the learner.
Higher capacities were generated on demand, including on the first
size-four deployment. This is online rule generation, with cold
reconstruction possible throughout.

## Exact results

The [independent grader](atoll_check.py) partitions the pair edges
into cliques representing shared stations. No pair edge may be spent
twice. It computes exact worst-case adaptive query cost by branching
over every triple and all compatible inventories.

| Five-source census | d = 2 | d = 3 |
|---|---:|---:|
| Legal inventories reconstructed | 794/794 | 2,214/2,214 |
| Pair records at minimax cost | 729/729 | 783/1,019 |
| Sum of worst bills across pair records, learner / oracle | 65 / 65 | 1,280 / 971 |
| Triple readings across inventories, all candidate triples | 1,110 | 4,900 |
| Single outsiders only | 430 | 4,900 |
| Add group bounds only | 400 | 4,900 |
| Add implications only | 130 | 4,210 |
| Both | 130 | 4,210 |

No five-source record at d = 2 needed more than one purchased triple.
The analytic direct planner tied on every inventory there. The two
removal controls jointly show that propagation mattered in the census.
The group bound mattered above the census sizes. **No tested job needed
both mechanisms for a lower bill than either one alone.**

| All pairs meet | Common station at boundary | Plane at boundary | Common station one above | One above without grouping |
|---|---:|---:|---:|---:|
| d = 2, boundary 3 | 1 | 1 | 0 | 0 |
| d = 3, boundary 7 | 35 | 35 | 0 | 56 |
| d = 4, boundary 13 | 286 | 286 | 0 | 364 |

Entries count additional triple readings. At d = 2 the alternative is
the three-edge cycle. For d = 3 and 4, points and lines of the finite
planes of orders two and three give explicit alternative inventories.
Labels were shuffled. In every alternative any two sources meet once.

## Why the cutoff is real

Suppose m sources have d stations each and every pair meets exactly
once. If a station is not common to all, choose a source missing it.
Every source through the station must meet the chosen source at a
different place. Otherwise two sources would share two stations.
So at most d sources contain that station. If no station is common,
count the other sources from one reference source. Its d stations
can each cover at most d−1 others. Therefore

    m ≤ 1 + d(d−1).

[Five Lean lemmas](Atoll.lean) verify the bound via an injection into
a rectangular array of slots. [FormalGen](atoll_proof.py) rejected
a mutation tightening the statement by one. The proof uses a source
index offset and slot index offset of one. Kernel coverage excludes
Python, the construction of planes and the minimax search.

Here is why the learner recovered the bound without being given the
count. In the no-common-station layout of three sources, each has
r = d−2 private slots. An outsider meeting all three can touch a
shared pair slot plus one private slot of the remaining source, at
most 3r such placements. Otherwise it needs three private slots.
Fixing the first two private choices already prevents another use
of that pair. At most r² remain. The cyclic choice of third slot
(i+j) modulo r attains that bound when r is positive. It respects
the relaxed overlap cap. Thus the exact relaxed capacity is

    3r + r² = d(d−1) − 2.

The stored maxima are 0, 4 and 10. Three initial sources give the
bound above. The cyclic construction need not realize a complete
pair record in general. Sharpness for the tested complete records
comes from the explicit alternatives.

At equality any nonstar has exactly d users per occupied station,
by saturation of the same count from every source. Thus d−1 positive
triple readings through one fixed pair certify the star. For d = 2,
3 and 4 any smaller list of positives embeds in the rival by relabeling.
For d = 4 this includes two triples overlapping in zero, one or two
positions. The [post-run checks](atoll_limits.py) verify the overlaps.
At d = 3 they also enumerate the 30 labeled decompositions of all
seven-source pairs into triples, add the star and compute minimax seven.
A short certificate for one outcome is distinct from minimax depth.

## Why two stations are special

View each two-station source as an edge. For a mutually meeting triple,
another edge touching exactly one or all three forces a star. An edge
touching exactly two creates another mutually meeting triple on those
two edges and itself. The two answers must be opposite. Both rules
appear in the learned table.

Propagate these flips. In a component of linked triples with no forced
answer, any outside edge touching an included triple must touch exactly
two of its members and thus belongs to a linked triple. The triples
therefore cover the entire connected edge component. If there is more
than one triple, at least one is a star because linked answers alternate.
All neighbors of this star are edges between its leaves. No further edge
can touch a leaf without touching the star. Consequently the component
uses at most four stations. A lone unresolved triple also uses at most
four. On four slots, adding an unused slot if needed, replace every
edge by its complementary pair. All pair contacts survive and every
triple answer flips. Discard unused slots. This gives two inventories
per unresolved component, independently. One triple per such component
is necessary and sufficient for any number of sources.

Integer evidence matters already on four sources. With size two and
all pairs meeting, the common intersection has size one. Assign a
quarter unit to every membership pattern including empty, then one
extra unit to empty. This positive fractional solution agrees with all
sizes and pairs but gives the full intersection weight one quarter.
Linear recombination and nonnegative real weights alone cannot force
the integer conclusion.

## First miss and handoff

At d = 3, source 0 meets 1, 2, 3 and 4. The only further meeting is
between 1 and 2. Sources 3 and 4 must use different stations of 0,
neither used by 1 or 2. Only one slot remains. Hence 0, 1 and 2 meet
together. The Compass bought that answer. Its two outsiders had
identical profiles and it allowed them to share a slot even though
their paid pair reading was zero. Relaxing that single zero really
does admit the opposite answer. This is the smallest source count
where this miss occurs at d = 3. With four or fewer sources a disputed
triple has at most one outsider and every feasible placement extends
by private padding. This argument concerns forced answers from the
initial pair record.

Across 3,017 jobs the learner bought 4,984 extra readings. Total cost
was 388,874 tuples, 930,972 path launches (471,300 mandatory), 1,861,944
hops, 542,098 comparisons, 183,894 request and 71,605 response bits.
Each count crossed a restored nonzero byte. Registers exclude framing
and setup. The final .holo is 9,711 bytes after 17 updates. Persistent
generation tested 3,264 slot subsets versus 1,034,640 cold. Both made
93,824 choice comparisons. A fresh learner with the same Shoal parent
reconstructed every question and proof trace. Strict irreplaceable
learning links remain zero. This control tests the new state only.

Record CPU 2.39 seconds including live 0.30, cold 0.98, controls 0.60,
oracle 0.03 and archive 0.03. Peak 420,704 KiB. Controls replayed known
answers. No timing advantage claimed. Stop this panel. The next
question is whether the learner can discover which discarded relation
would falsify a projected explanation, and change its own projection
without receiving an instruction to keep that relation.

Run from this directory.

```sh
python3 -B -W error audit_atoll.py check
python3 -B -W error atoll_limits.py
"$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B atoll_proof.py
```
