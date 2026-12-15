# Study 248. Choosing complementary observers

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh swarm248.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated intervention audit on 76 numerical Picard levels
OFF-FRAME: find raw evidence against a monotonicity assumption

**A team selected before any new readings exposed every reversal within
the stated fault model.** A single reader asking the very same questions
matched it. What mattered was choosing questions whose answers could
contradict one another, then sharing those answers. A vote on the
individual observers' conclusions would have missed every reversal.

The [plan](PLAN248.md) and [selected teams](selected248.json) were
frozen in `dea76bbf8` before full grading. We already knew the 76
numerical levels, the three active addresses from a prior calibration
and the instrument assumptions. The selection code never saw the
spectra or grades. No new spectral bands were used. These are
simulated controls, not observed physical faults.

## Return to the 77 misses

![Two missing observations and their costs](REPAIR248.png)

In [Study 247](REVISION247.md) we combined two readers' records after
the fact. The newer reader's 3,158 replies admitted 89 possible wirings
including clean. Replaying the older reader narrowed those possibilities
to one on **every** panel. Yet only 990 of 1,067 affected row and wiring
combinations had a directly observed contradiction. In this family,
identifying the wiring made it possible to infer an answer that neither
reader had measured.

The two recurring gaps were row 26 on levels 12, 23, 32 and 34, and row
52 on levels 5, 32, 34 and 35. The second is the first example in
[Study 246](CHALLENGE246.md) where the individual buttons were silent.
These are two quartets, sharing levels 32 and 34 with opposite signs.
The 77 misses count the same rows under different wirings.

| Starting evidence per panel | Extra replies in the worst case | Strategy |
|---|---:|---|
| Study 247 alone | **36** | Freeze the entire extra list before any reply. |
| Study 247 alone | **27** | Reconsider the remaining questions after every reply. |
| Both previous records | **2** | Ask only on rows still missing a direct witness. |

In all three regimes we got 1,067 of 1,067, covering 66 reversing
wirings with zero false alarms on the other 23 including clean.
These costs solve one task. For every reversed row, exhibit a paid
clear reply at a smaller request and a paid warning at a strict
superset on that same instrument. A correct inference from the model
alone does not qualify.

* **Fixed.** [The complement selector](complement248.py) derives the
  surviving wirings from the paid single-reader log. A possible
  reversal requires a new answer on the affected row with exactly the
  affected active singleton pressed. Otherwise its evidence there is
  identical to the monotone clean row. The 36 disjoint row and singleton
  requirements give a lower bound. Asking each singleton with every spare
  pressed satisfies all 36. The other endpoint was already paid. This
  uses 432 button presses on 27 rows.
* **Adaptive.** [The adaptive reader](repair248.py) asks first about
  the outstanding requirement with the most surviving hypotheses that
  need it. It discards hypotheses inconsistent with each new bit. One
  wiring has 27 affected rows with no existing witness, so even an
  adaptive reader must pay at least 27 in the worst case. The measured
  range was 2 to 27. A 27-reply list used on every panel would not
  suffice.
* **Both logs.** There were 45 wirings needing zero new replies, 11
  needing one and 33 needing two. Each missed row needs at least one
  new answer. On inspection the same two requests suffice for every
  panel. Repeat mask 14319, the pilot with all spares and neither
  contrast control, on rows 26 and 52. This **retrospective** fixed
  pair was replayed even on the clean panel. Both requests were new
  on all 89. Acquiring both earlier records already cost 3,346 to 3,610
  distinct replies per wiring. Buying the old log just to save questions
  would be more expensive than either single-log strategy.

See the [36 requests](complement248.json) and [per-wiring replay](repair248.json).
For comparison, applying the general nine-question team below to the
62 initial warnings uses 558 replies. The 247 log contained 372 of those,
leaving 186. The smaller 36-question solution also uses the constraints
implicit in that log.

## Choosing a team on a fresh row

![A six-column code separates every ordered spare pair](SWARM248.png)

Assume three known active addresses among fourteen buttons. Their
ordinary response on a row is a monotone Boolean function. A one means
the warning clears. On an initially unresolved row the empty request
returns zero. A fault changes the effect of one active singleton into
one of the other seven active settings when a hidden condition on
spares is met. All other active settings retain their meaning.

Each candidate observer receives three mutually incomparable masks.
It cannot witness a reversal by design. It can supply an endpoint to
a teammate. The [group constructor](design248.py) supplied 13 observers.
The [selector](select248.py) evaluated all 8,192 subsets. It selected
the smallest team whose comparisons cover every possible reversal,
then broke ties by presses and a deterministic order. We supplied the
library and the fault families. The Compass chose the teams.

| Allowed trigger | Wirings incl. clean | Observers | Replies per row | Presses | Reversals on the last 33 levels |
|---|---:|---:|---:|---:|---:|
| A spare is on | 232 | 3 | 9 | 78 | 44,165 |
| Exactly one of two is on | 1,156 | 6 | 18 | 102 | 318,945 |
| One specified spare is on and the other off | 2,311 | 8 | 24 | 156 | 637,890 |
| Any one of those mechanisms | 3,697 | 9 | 27 | 195 | 1,001,000 |

The final line combines the three families, counting clean once. The
610 warning rows on the last 33 levels give 2,255,170 row and wiring
cases for this line. All 1,001,000 reversals had direct witnesses and
none of the other cases were flagged. These are exhaustive simulated
combinations on shared rows, not independent samples. Nominal and stress
produced identical profile digests. We count them separately.

The [grader](swarm248.py) rebuilt the response profiles from all 76
levels, checked them against the earlier archive digests, and evaluated
every relevant covering edge for each of 19 monotone unresolved profiles.
The full table for one fault needs only four or five coordinates because
the other spares are inert. It replayed the actual 14-bit requests for
every placement and used exact profile multiplicities for the archive
counts. The [merger](join248.py) checks binding, row, sender, mask, bit
and duplicate consistency. It validates the labels provided by the
simulator. It cannot authenticate a dishonest sender.

For the ordered case we independently shuffled which spares went into
each group while retaining group sizes, unique requests and press count.
The 128 trials covered 11,677 of 14,080 ordered pair opportunities
(**82.93%**). None covered all 110. We scored group separation directly.
A firing group between empty and full spares exposes either sign of
change. Without a firing group the transcript equals clean. Group
coverage is therefore exact for this control. The original design
and the single reader running it both covered 110 of 110.

## Why 9, 18, 24 and 27 are exact here

These lower bounds allow any fixed list of raw questions, regardless
of team or library. They apply to a fresh unresolved row, guaranteed
direct evidence, the stated families and three known active addresses.
A reply costs one bit however many buttons are pressed.

Fix one active button A. Think of every request having exactly A active
as a set of spares. A **loss** can be forced by a clean function that
clears exactly when A is on, with a fault replacing A by the empty set.
A witness must end at a triggering request above a smaller observed
request with the same active singleton. Therefore the nonminimal sets
must activate every allowed trigger.

For **a single spare**, that needs at least two questions per active
singleton. A gain can also require a particular active pair AB. Let the
clean function clear exactly when C is on. Replace A by C on the trigger.
Adding B then loses that gain. A larger request still containing only A
cannot lose it because the spare stays pressed. Adding C clears. Thus an
AB request is necessary. Each of the three pairs can be forced, giving
six singleton questions plus three pair questions.

For **two spares**, a gain can be forced by a clean function that clears
when either of the other active buttons is on. Replace A by one of those
buttons. Only turning off the trigger while still asking about A can
lose that gain. Thus the nonmaximal sets must also activate every trigger.

For XOR the spare membership words across triggering tests must all
differ. Four bits are necessary for eleven spares. For ordered triggers
no word can contain another. With k bits, at most C(k, floor(k/2)) such
words fit. To see this, count the permutations whose first r entries
give a word of size r. Each word accounts for a fraction 1/C(k,r),
and incomparable words cannot share a permutation. Five bits hold at
most ten words, so six are necessary.

Call those minima k. Could k+1 requests at A suffice? The nonminimal
and nonmaximal requirements force unique bottom and top requests.
Every other request lies between them. For XOR the top must contain at
least ten spares, since two omitted ones could never be separated.
After discarding the bottom, the top contributes the same bit to those
ten. Three remaining bits distinguish at most eight. For ordered gates
all eleven spares must occur in the top. The other five nonminimal bits
would need eleven incomparable words, again impossible. Hence k+2
questions per singleton are necessary. The scripts achieve these bounds
with empty and full spare sets and suitable intermediate groups.
This gives 18 for XOR and 24 for ordered gates. Ordered codes also
separate XOR pairs. Adding the three necessary active pairs for
persistent single-spare gains gives 27 for the combined family.

## Where the guarantee breaks

A separate challenge lets a spare interaction fire on exactly one
nonempty spare subset. The 27-question team witnessed **7 of 2,047**
such triggers in the test with a fixed active singleton. For example
mask 2049 cleared while 2561 warned, yet the record looked clean.
This changes the assumptions. A clean record alone cannot certify an
unspecified instrument. The next useful test is whether a reader can
recognize when the supplied fault families have become inadequate.
This example shows why it may need a genuinely new observation.

[Full score data](swarm248.json) | [OpenCode workflow and suggestions](DELEGATE248.md)

## Reproduce

Use the Study 247 Python environment with managed disk-backed Scratch.
No model access is needed for the numerical checks.

~~~bash
set -e
for step in select complement swarm repair figure
do
    bash ../compass_cpu.sh "${step}248.py" --check
done
bash ../compass_cpu.sh -m unittest -q test_248 test_flash248 test_blind247 test_247 test_246 test_245 test_244 test_243 test_symmetry242 test_discover242 test_mera242 test_242 test_band_audit242 test_hop242
~~~

carrier: catalytic_tape
geometry: inclusion of requests, separated spare addresses and paired witnesses
tape-native loop: replay 246's early borrowed tape, restore it and verify the recorded digest
repro: bash ../compass_cpu.sh swarm248.py --check
hardware dependency: none
