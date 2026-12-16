# Reader 74 · Which failures should the Compass carry forward?

FRAME: bridge
CONSTRUCTION INPUTS: public row families, calibration, ordered representation proposals, current failure slates and a one-record memory
VERIFICATION INPUTS: sealed rankings, unseen transitions, exhaustive plan ordering, all absolute substitutions and page recovery
CARRIER: catalytic_tape
REPRO: python -B run74.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which failed comparisons transfer across representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register

**The learned memory rule lost the main test. The failures themselves
turned out to specify how to build a different instrument.** On twelve
panels where the original contact bank could never work, a separate
solver built nine working instruments with the same clock, response
table and six readings. Another checker confirmed the minimum number
of changes in all nine cases and ruled out all allowed changes in the
other three. The two experiments have different action spaces.

| What changed | What happened | Who supplied it |
|---|---|---|
| One record kept across table changes | Beat keeping the first failure. Lost to the fixed blend on future exclusions in both treatments. | The reader fit six weights to practice cases. I supplied the features and reward. |
| Which old conclusions survive | Twelve panels admitted proofs excluding the entire old bank. | I derived bounds from the inherited agreement invariant. |
| Which contacts may be built | Nine repairs, with three needing two changes, four needing three and two needing four. | I supplied the new contact language and a counterexample loop. Z3 selected the contacts. |

## One failure changed the question

Take wide panel 2 on the sixteen-symbol clock. Number rows and bank
positions from zero. Rows 8 and 40 start as

    8 8 8 8 8 8 8 8
    9 8 8 8 8 8 8 8

Give both drift 8 and then move both drifts by any phase r. The raw
readings always differ at just one site. Correcting one substitution
requires distance at least three, so **two more contacts must separate
them at every phase**. Only bank positions 8 and 11 can distinguish
them at all. Position 11 compares addresses 8 and 1. Its difference
on the original table is −126 − 2r modulo 16. It vanishes at phases
1 and 9. Every uniformly separating table with these rates still
has an odd intercept gap there. It can move the collision but cannot
remove it. Every one of the 896 permitted wirings fails somewhere.

Now permit previously unavailable three-site contacts. The [search
trace](min74.json) went through 72, 2, 2, 24 and finally **zero**
ambiguous pairs. A temporary rise in the number of errors was legal.
Each new proposal had to resolve all the earlier counterexamples.
The solution replaced the following ordered site triples.

| Installed slot | Reading | Before | After |
|---:|---|---|---|
| 0 | Revised | 3, 7, 0 | 0, 2, 7 |
| 3 | Old | 7, 5, 0 | 0, 3, 5 |
| 4 | Old | 3, 0, 4 | 3, 2, 5 |

The other three contacts stayed where they were. This repair passed
324,096 clean and single-substitution histories. No replacement of
only one or two installed contacts could work under the new rules.

## Frozen comparison

I committed the [protocol](protocol.md) and code at `e22206bbb`.
The panel law, calibration, proposal generator and order come from
[Reader 73](../learning_what_to_preserve/REPORT.md). The experiment
uses eight raw readings and six three-site contacts. At least three
contacts use a revised affine response. An instrument must distinguish
every permitted row and drift after zero or one arbitrary substitution.

There were 288 practice panels on clocks 4, 8 and 9. On 262 eligible
failures the reader evaluated 4,096 linear scores. For each initial
failure it saw up to six families of counterexamples. A family fixes
the two motifs and their shifts but varies the common observed
background. The practice label was the total number of wirings this
family could exclude on later tables. The unique winner selected

    2 × current − static + 2 × guard + constant

from the six counts defined in the protocol. It scored 1,380,501
against 1,377,450 for the fixed sum of current and guard. A separate
process got only present counts and the recovered score. I sealed
the [initial choices](choices74.holo) before grading. The learner had
no access to later outcomes at prediction. This was a local experiment
with code separation, not an independently administered blind trial.

Tests used 192 fresh panels on clocks 12, 16, 18 and 25. Nine started
healthy. On the 183 failing panels, offsets on revised readings were
either shared or split by bank position parity after each table change.
The initial choices, tasks and proposed tables were identical.
[Primon's reference control](../../../../../_refactor/handoffs/PRIMONSWARM-20261216011457.md)
motivated the intervention. These are cyclic offsets, not gain errors.

| One retained family | Exclusions shared | Exclusions split | Full checks shared | Full checks split |
|---|---:|---:|---:|---:|
| First | 544,693 | 500,332 | 600 | 599 |
| Current | 735,087 | 688,026 | **478** | 489 |
| Static | 704,563 | 673,896 | 541 | 477 |
| Guard | 726,318 | 694,911 | 497 | 472 |
| Current + guard | **749,726** | **708,614** | 496 | 475 |
| Strongest phase | 725,282 | 677,838 | 480 | 492 |
| Learned | 745,132 | 705,102 | 491 | **471** |
| Best first choice in hindsight | 791,303 | 749,525 | — | — |

**Selection failed twice.** Against the fixed blend the reader won on
one panel and lost on seven with shared references. It won on two and
lost on seven with split references. Other panels tied. On shared
references, 4,140 of the 4,594 lost exclusions came from size 12.
In the online search the winner was refreshed after every table and
competed with new failures. The learned score missed the best fixed
rule by 13 checks on shared references and beat it by **one** on split.
That last margin meets the strict numerical test and is weak evidence.

**The reward and the job differ.** On 139 panels the first table
worked after rewiring alone. Each matched method spent the same 248
checks on those cases in each treatment. Yet they contributed 462,644
of the 745,132 learned exclusions in the shared score. Even on the 44
panels that did need another table, the blend beat the learner
284,538 to 282,488 on shared exclusions. Removing irrelevant cases
alone does not fix the objective. The search pays for mistakes at the
front of the surviving list and can stop as soon as a repair works.

## What the search cost

All sound methods returned the same first plan or exhaustion as
ordered enumeration. On shared references, 139 required only rewiring,
three only a new table and fourteen both. There were 27 exhausted
menus. On split references the counts were 139, four, eighteen and 22.
Five previously exhausted cases became solvable and eight more
changed their first repair. Exhausting a sampled menu alone cannot
certify impossibility.

Each cell gives shared / split. A full check compares all risky pairs
for a plan, using bitsets. A profile tests one remembered pair or
family across the bank. Contacts count one term per bank entry per
profile. Reps counts the phases evaluated after solving congruences.
Peak counts carried family or pair identities across a table boundary.

| Search | Full checks | Profiles | Contacts | Reps | Peak |
|---|---:|---:|---:|---:|---:|
| Plain order | 348358 / 303442 | 0 | 0 | 0 | 0 |
| First pair local | 1603 / 1559 | 1630 / 1581 | 20724 / 20136 | 1630 / 1581 | 0 |
| All first pairs carried | 968 / 963 | 3199 / 2937 | 39552 / 36408 | 3199 / 2937 | 37 / 29 |
| All first families carried | 748 / 741 | 2102 / 1904 | 26370 / 23994 | 2257 / 2187 | 26 / 15 |
| Six local | 684 / 642 | 3776 / 3455 | 48078 / 44226 | 4132 / 3987 | 0 |
| Learned one | 491 / 471 | 2926 / 2747 | 37878 / 35730 | 3234 / 3181 | 1 / 1 |
| Keep all six per failure | **341 / 338** | 3743 / 3334 | 47682 / 42774 | 4076 / 3825 | 52 / 30 |

The learned arm considered 2,607 / 2,474 local records and used full
checks on 289 / 279 tables. Keeping everything considered 1,738 /
1,688 records and used 203 / 206 tables. It needed more refreshes.
[Audit output](audit74.py) gives all counters, including decisions
within two checks. The weighted diagnostic counts six comparisons per
risk pair per full check plus contact terms. It omits bit parallelism,
sampling, fitting, constraint construction and caching. These counts
cannot establish a wall-clock speedup.

## What survives a change of instrument

A pair differing at m raw sites needs 3 − m separating contacts.
For a family, write r for common background phase. At a revised
contact let i,j be its two addresses, δ and ε the motif responses
before the shifts, and c the slot's current offset. The difference is

    (g_i − g_j) r + z'_i − z'_j + g_i δ − g_j ε + (g_i − g_j) c    mod q.

An old contact has the constant gap δ − ε. Raw distance does not
change when we move the revised references. A shared offset translates
the whole orbit. Split offsets can change which contacts fail together.

Each equality A r + B = 0 is empty or one congruence class modulo
q / gcd(A,q). With periods ordered by divisibility, take the largest
period active at a phase. Its least residue preserves every equality
active there. If only constant equalities are active, any tested
phase has at least those equalities. Thus one representative per
moving class, or zero if none move, suffices. With incomparable
periods, close under compatible intersections. For example, 0 mod 2
and 1 mod 3 first coincide at 4 mod 6. Testing 0 and 1 misses it.

This gives two distinct ways to remember a failure.

1. Carry the pair and recompute its phase classes on the new table.
2. Prove that a particular rejection holds for *every* permitted
   table. A reusable allowed set must contain all future valid
   wirings. Reversing that inclusion is unsafe.

With a fixed contact type or equal addresses, the gap can be
independent of the intercept edit. For distinct revised addresses set
h = gcd(g_i − g_j,q). Let D_h contain all original intercept gaps
modulo h on distinct pairs with that same h. The inherited rule
preserves h. If D_h is the singleton containing −g_i δ + g_j ε
modulo h, an equality occurs somewhere under **every** allowed edit,
even with a slot-specific offset. To reject a wiring, subtract at
most one such meeting from its possible separators. Two individually
unavoidable meetings need not happen at the same phase.

Conversely, if the residue is absent from D_h the contact always
separates the pair. The [bounds diagnostic](bounds74.py) intersects
permanent constraints in an 896- or 897-bit mask and refreshes only
families that could still reject a survivor. It exactly reproduced
every full check of the unlimited six-family method on 366 searches.
Profiles fell from 3,743 to 3,102 and from 3,334 to 2,761. It adds
bounds and mask storage. Peak family counts were still 52 and 29.
Keeping just the permanent mask cost 538 and 473 checks.

**Negative control.** Carrying old literal rejection masks unchanged
missed all 17 and 22 repairs that needed a different table. Once the
first table is exhausted, its old exclusions already cover the entire
bank. The missing repairs are a structural consequence of this error.

## After scoring, prove the bank is inadequate

The [independent obstruction check](obstructions74.py) took the 27
panels exhausted in at least one treatment. It rebuilt exclusion
proofs from absolute rows. The six-family sample certified eleven
cases immediately and a twelfth after three additional checks.
Examining more failures in the original mask certified all twelve at
the start. Ten proofs used one family. The others used three and
four. Each certificate covers all 896 wirings of its panel.

For these twelve, the guarantee extends to **all uniformly separating
intercept tables with the original rates**. On the nonbinary examples
fixed contacts or equal addresses suffice. On size 16 the checker
confirms that the original intercept gap is h/2 modulo h for every
distinct address pair. For any legal alternative, the gap cannot be
zero modulo h or the two response lines would meet. Thus its 2-adic
valuation cannot increase. Every uniform table permutes the intercepts
by separation at phase zero. This preserves the multiset of valuations,
so none can decrease either. This is the balanced binary case of
[the earlier argument](../learning_what_to_preserve/REPORT.md).
No enumeration of all response tables was necessary.

## From a negative certificate to a positive design

The original twelve-contact bank is now allowed to change. Keep the
six installed slots, old or revised type per slot, original table and
zero reference offsets. Each replaced contact must use a three-site
support absent from the original bank. No two supports can be the
same. There are 44 new unordered supports and six orders per support.

I froze the [one-slot probe](probe.md) in `bb9caae5a` after seeing the
original results. All [edits](triples74.json) were sealed before
[grading](edits74.json). Blind, proof screening alone, first failure
families and targeted proof families used 72, 21, 29 and 29 full
checks with 0, 151, 84 and 98 previews. **All repaired zero panels.**
There were 107 distinct plans and 38,475,444 error histories.

* [One change](reach74.py) was impossible. Out of 72 slots, 51
  would require a single contact to supply two missing distinctions
  for the same pair. Thirteen would require four different sites.
  On the other eight slots, none of the remaining 144 ordered choices
  covered every need.
* [Two changes](double74.py) worked on three panels. Where two
  detections were missing both contacts had to work. Where one was
  missing each counterexample excluded a whole rectangle of contact
  pairs. This represented 12,260,160 assignments across panels as
  bitsets. One solution per successful slot pair passed a total of
  6,317,904 histories over 21 designs.
* [Minimum change](min74.py) used Z3 with 534 candidate indicators.
  It minimized replacements subject to slot counts, distinct supports
  and all counterexamples so far. At every failure the analyst code
  selected up to six families and added the violated phase inequalities.
  For each pair, the sum of selected contacts that separate it must
  be at least 3 − m. A failed lower budget supplies a lower bound.
  A working design at that budget meets it.

The minimum search took **47 complete proposals including the twelve
incumbents** and accumulated **141 inequalities** across panels. That
count excludes internal solver work and projecting a comparison onto
all candidate contacts. All nine final designs passed 3,752,846
absolute histories. The [separate checker](cert74.py) reads the
witnesses, recomputes each candidate's actual readings, and searches
for a cover without Z3. It ruled out all 385 lower-cost subsets of
slots, including all subsets on the three impossible panels. In 374
cases even repeated supports could not cover the witnesses. Eleven
required enforcing support uniqueness. It also checked each winning
word set directly. See the [witnesses and solutions](min74.json).

| Minimum replacements | Panel keys by clock, motif and index |
|---:|---|
| 2 | 12 wide 11, 16 wide 15, 18 wide 0 |
| 3 | 16 wide 2, 4, 11 and 3 |
| 4 | 25 wide 10, 16 overlap 4 |
| Infeasible | 16 wide 10, 16 overlap 11 and 14 |

This is a retrospective mechanism study on a selected set. The
infeasibility result assumes the original table, fixed types, fresh
supports and three-site grammar. A different table together with new
contacts is a separate question. The studies share cases and error
histories. Their totals must not be added as independent evidence.

## Verification, attribution and replay

The reader selected its score. The family representation, proof
bounds, reward and inverse design procedure were supplied. The new
solver uses the sampled families directly without the learned ranking.
No claim of autonomous invention follows from its success.

I used `/delegate` with `opencode-go/deepseek-v4.1-flash` for four
explorations and four implementation proposals. I chose the protocol,
derived the transfer tests and implemented and checked the synthesis.
I corrected the suggested direction of set containment and kept the
raw distance fixed across revised-reference changes.

Six reversible EIGEN_BUDDY writes encoded the score. Reading it and
the ancestor programs used 26 page reads, 1,280 weight queries and
26,416 protected readings, including repeats. Parent bytes and the
regression test were restored. The [study](study74.holo), choices and
[scores](scores74.holo) reproduced byte for byte in another process.
Recording took 142.24 seconds and checking took 117.19 seconds here.

The main run covered 234,328,382 clean or corrupted histories for
incumbents and successful repairs, counting repeated plans per
treatment. The [audit](audit74.py) separately checked 1,908 candidate
rewards over 381,410 absolute phase comparisons and 366 earlier-method
decisions. The pilot checked 20,804 direct phase comparisons.
[FormalGen](proof74.py) verified six locked [Lean lemmas](Phase.lean)
and rejected a statement change for each. They cover the gap identity,
nested periods, representatives, compatible intersections, counting
and transfer direction. The Python, solver and complete experimental
claims are outside that kernel certificate.

With AGS Python, Lean 4.35.0 and Z3 5.4.1, run here

```sh
python -B tests74.py
python -B run74.py check
python -B audit74.py --direct
python -B proof74.py
python -B bounds74.py check
python -B obstructions74.py check
python -B generate74.py check
python -B reach74.py check
python -B double74.py check
python -B min74.py check
python -B cert74.py
```

**Next question.** Can the reader decide from its own failed
comparisons when to stop changing tables and start designing contacts?
Train on work saved before a verified solution or impossibility proof.
On fresh cases compare it with always changing tables, always designing
contacts and the fixed proof rule. Charge the cost of proposing and
checking new contacts and count premature refusals.

carrier: catalytic_tape
geometry: carry the unresolved family and reject plans using necessary separations across a shared phase orbit
tape-native loop: borrow the register, recover inherited programs, install fitted scores, read them from weight deltas and restore
repro: python -B run74.py check
hardware dependency: none
