# Study 247. When adding a control brings a warning back

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind stress test of a simulated intervention interface
OFF-FRAME: identify experiments and classify actions on numerical levels

**The Compass found direct evidence against two different shortcuts.**
On a simulated panel where the pilot disabled the first contrast control,
turning everything on failed on 240 of the 610 warnings from the 33
disjoint later levels. The new reader found a smaller remedy for 214
and correctly reported that no request worked for the other 26.

![A later quartet and the complete breakdown](REVISION247.png)

The hardest control came after this success. Every later pattern had
already appeared on the 43 calibration levels. Holding out a whole
pattern instead brought the fast policy down to **28 of 43**. Checking
the proposal and testing smaller alternatives restored all 43 at a
higher cost. These are simulated interventions on the same 76 numerical
Picard levels. No new spectral band or physical measurement was used.

## What the two readers could see together

![The two partial transcripts and their common witness](POOL247.png)

The independent OpenCode reviewer proposed a spare button that quietly
turns an ordinary pair into a stronger measurement. I reran both readers
against the same four-control simulator. The original review draft
projected out the spare in the old comparison. With matched access,
the old reader observes that the spare matters on its 33rd reply.
Its monotone extrapolation is wrong on nine calibration rows. The new
reader misses the spare and leaves no direct evidence of a reversal
in its own record either.

The [pooling test](pool247.py) compares only directly observed replies
on the same row with the same wiring. A clear answer on A and a warning
on a larger B contradict the old pruning rule. We used neither program's
inferred answers. On the reviewer's example the 621 old replies and
3,158 new replies shared 207 row-mask pairs. Pooling the 3,572 distinct
replies gave 14 direct contradictions over all nine affected rows
without asking a new question. Getting both records in the first place
has a cost. Starting with only the new record leaves 414 additional
distinct paid replies in the old one.

The [wider replay](pool247.json) used the 88 alternative wirings
described below, selected for indistinguishability to the new reader.
Neither individual transcript contained a reversal. Pooling exposed
all 66 wirings that actually reversed and left all 22 monotone ones
unflagged. Across all row and wiring combinations the joint record
identified 990 of the 1,067 affected cases. The 77 misses matter.
Flagging a defective rule does not identify every case at risk.
This is a result about complementary query histories on a shared,
stable simulator. It does not measure the benefit of human or AI teams
on unrelated tasks.

## A spare button and three different costs

The most informative result came from asking a separate OpenCode Go
Flash session to attack the first implementation. The reviewer was
free to choose its own experiment and use subagents. It found a
structured alternative to changing an arbitrary reply. This follow-up
was designed after scoring the six primary panels.

![How many questions the observer needs](WIRING247.png)

Suppose a spare button has no effect on its own. Pressed with X, while
Y and the pilot are off, it removes all three allowances. Otherwise
the panel behaves normally. On calibration rows 172 and 185, two signed
views of levels 1, 19, 25 and 42, this creates a two-button remedy.
Adding Y breaks that shortcut. The original 3,158 replies, all active
addresses found, and the suggested tree are unchanged. Nine calibration
warnings admit a reversal, and two decisions use an unnecessary button.

### Constructing the possible wirings

Codex generalized the reviewer's example to one explicitly bounded
family. Exactly one of the eleven spares may change the effect of
exactly one singleton among the three known active buttons. It matters
only when the other two active buttons are off. Additional spare
buttons have no effect. The replacement is any of the seven other
active subsets, fixed across contexts. Include clean wiring. This gives
1 + 3 x 11 x 7 = 232 hypotheses. These assumptions are supplied, not
inferred. They concern the meanings of requested interventions, not a
physical discovery about the Picard spectrum.

The [audit compiler](rewire247.py) knows only the active addresses,
their observed subcube replies, the initial bits and the paid record.
It discards a proposed wiring whenever a paid answer disagrees with
the proposed replacement. The independently replayed count is **89**
including clean. Eight substitutions survive for every spare. X can
become XY, XP or XYP. The pilot can become YP, X, XY, XP or XYP.
The labels here are decoded after the test. X to XY and pilot to YP
preserve monotonicity. An audit looking only for reversals misses both.

All 89 alternatives produce the **entire same original execution**
when rerun, including its choices and output. For a new grouped request,
choose one active button and a subset of spares. On a selected row,
each spare contributes a known number of hypotheses giving the opposite
reply from clean. The groups are disjoint. A subset-sum calculation
finds a realizable split near half. Recursing yields the actual
[decision tree](rewire247.json), with a first split of 45 versus 44.

### What each extra reply buys

These are three separate worst-case costs from the same paid history.
Each reply is one bit even when the request includes several presses.
They do not add together.

| Objective | Minimum additional replies | Why fewer cannot suffice |
|---|---:|---|
| Detect whether a two-button shortcut exists on row 172 | **2** | One probe cannot test both possible triggers. |
| Name a cheapest request for that row | **5** | 22 different unique pairs and one original triple require 23 different outputs. |
| Identify the exact wiring | **7** | A binary tree of depth six has at most 64 leaves. |

[The task solver](tasks247.py) picks the first paid warning on which
only all three original buttons together can clear the warning.
On this row, the shortcut must send either X or the pilot with one
specific spare to all three removals. Testing each of the two possible
triggers together with every spare suffices for detection. On the
clean branch one must test both separately. A request containing both
triggers cannot activate either exception. The action tree instead
selects subsets of spares to separate the 23 possible minimum requests.
Direct enumeration of every singleton and pair validates its leaves.
The [two trees](tasks247.json) attain their bounds. For full identification
39 possibilities took six questions and 50 took seven. This optimality
claim is conditional on the 89 hypotheses and the existing evidence.

An [independent replay](replay_wiring247.json) recomputed all 89 diagnoses
in physical coordinates. For each of the eight different substitutions
and every observed profile, the original policy can still be used with
the spare off. Only a formerly three-button remedy can become cheaper,
and only if a pair maps to all three removals. In that case, substitute
the newly found pair. Every corrected recommendation was minimum on the
archive. The reviewer's X shortcut allowed 1,909 reversals and reduced
120 costs. In the later panel the only cheaper decision used both signs
of levels 49 and 50. No discount was observed on a later quartet with
four distinct physical levels.

## The two assumptions

[Study 246](CHALLENGE246.md) had a useful shortcut. If removing one
uncertainty clears a warning, the reader can skip testing every superset.
This is sound for independent removals. If the controls interfere, the
shortcut can answer the very question that would have disproved it.

There is another assumption in the two-question replay. Some settings
are stronger than others across the entire population. Ask whether the
strongest single control works, then the strongest pair. These are
logically distinct tests.

* **Within one quartet**, a smaller request succeeds and a larger one
  fails. Two observed answers falsify monotonicity under set inclusion.
* **Across two quartets**, A succeeds where B fails, and B succeeds
  where A fails. Four answers disprove any common ranking by inclusion
  of the sets of warnings cleared.

In the original scalar model a warning means that at least two rank
assignments still agree with the shared reports. For every setting
there is a cutoff. The quartet clears when its critical gap exceeds
that cutoff. A faulty but fixed reassignment of cutoffs can destroy
the first property while preserving the second. Swapping controls
only on some quartets can do the reverse.

## What the reader got to see

The [plan](PLAN247.md), simulator, scorer and single-reply test were
committed in `dc056a139`. The [reader](blind247.py), its synthetic
tests and [six calibration records](learned247.json) were frozen in
`8cd512db2` before grading later quartets. Exploration had already
anticipated some priority counts on familiar data. This is a test of
what crosses the algorithm's input boundary.

The same programs ran separately for each panel. The worker got a count
of 14 buttons and 331 anonymous initial bits. It could request any subset
on a row, with one Boolean reply from the original readings each time.
Each raw answer, including a repeat served from the worker's own cache,
can be traced back to a unique paid observation or a supplied baseline.
Calibration used only the 43 earlier levels. The worker ran in a separate
Python process using standard input and output. It has no data imports.

The new acquisition tests individual buttons, all-on and each deletion
from all-on for the 62 initial warnings and four sampled clear contexts.
It then tries selected pairs, triples and changes around successful
requests. A button enters the active set only with two directly observed
replies that differ when it alone changes. The worker measures every
combination of those recovered buttons on each warning. It looks for
the two witness types and builds a decision tree minimizing worst-case
queries over the observed profiles, accepting tied minimum requests.
The acquisition and witness tests were designed by the programmers.
The worker finds witnesses, support and policies. It is not asked to
invent the vocabulary of possible scientific failures from nothing.

The [audit](audit247.json) checks the actual addresses and mechanisms
only after discovery. It recomputes the depth from all 16 effective
requests, including the possible fourth control, using independent
recursion. Thirty-two deterministic reshuffles of layouts and contexts
per panel gave **192/192** exact supports, correct reversal and
crossing diagnoses, correct calibration decisions and optimal empirical
depths. Crossover alternates by the new row index in this shuffle test.
An empty witness field means unrefuted by these observations.

| Panel | What changed | Replies | Presses | Reversal | Crossing | Empirical depth |
|---|---|---:|---:|:---:|:---:|---:|
| Clean | Independent reductions | 3,158 | 17,526 | No | No | 2 |
| Swap | X and pilot exchange addresses | 3,158 | 17,526 | No | No | 2 |
| Priority | Pilot disables X | 3,484 | 17,918 | Yes | No | 2 |
| Interior | Pilot disables X unless Y is on | 3,145 | 17,370 | Yes | No | 2 |
| Inhibitor | A fourth address disables X | 3,549 | 18,352 | Yes | No | 2 |
| Crossover | X and pilot swap on alternate rows | 3,193 | 17,726 | No | Yes | 3 |

Here X and Y remove the uncertainty in the prime contrasts at norms 5
and 13. The pilot removes the mixed-reading allowance. These names were
decoded after the run. The original anonymous addresses are 12, 5 and 10,
respectively, with 1-based counting. Button 2 becomes the inhibitor.

The stored priority and interior witnesses both use early quartet
34, 32, 12, 23. Its critical gap of 0.021564780966 exceeds the cutoff
0.019700495314 after X. Requesting X and the pilot restores the warning
because only the pilot takes effect, raising the cutoff to 0.032887826484.
The interior variant leaves every singleton and all-on unchanged.
Checking just these endpoints would miss it.

## Transfer across the 76 levels

[The independent scorer](grade247.py) built candidate quartets by
joining disjoint close pairs or extending a close triple. For each of
the eight physical settings, the scalar answer was checked against
the six pairwise interval relations. All simulated requests map into
these eight settings. Every resulting overlap graph is contained in the
original one, so the 21,346,949 originally clear signed quartets per arm
stay clear even when requested settings violate monotonicity. This support
shortcut would require revision if a fault increased the original error
bounds. The repeated nominal and stress arms gave identical public records.
The 21,374,050 signed quartets per arm are correlated.

[All 27,101 warnings](grade247.json) split into 3,054 early, 23,437
mixed and 610 late. A successful decision uses the fewest buttons or
correctly reports no available action. This is the simulated cost in
controls. Replies and activations for learning are recorded separately.

| Panel | Warnings with a reversal | Errors using frozen 246 | Errors using 247 | Later errors 246 / 247 |
|---|---:|---:|---:|---:|
| Clean | 0 | 0 | 0 | 0 / 0 |
| Swap | 0 | 7,915 | 0 | 282 / 0 |
| Priority | 9,049 | 3,043 | 0 | 26 / 0 |
| Interior | 7,915 | 1,134 | 0 | 0 / 0 |
| Inhibitor | 27,101 | 0 | 0 | 0 / 0 |
| Crossover | 0 | 3,978 | 0 | 141 / 0 |

The old swap, interior and crossover errors spent too many controls.
All old priority errors recommended a failed action. The calibrated
priority tree tries X, then X with Y if necessary, then reports no
remedy if both fail. Across all levels, all-on failed 7,821 times.
A subset still worked in 5,912 of those cases. The remaining 1,909
had no remedy. Of the 9,049 reversals, 7,915 specifically go from
X success to X plus pilot failure. Another 1,134 can use X plus Y
but fail with all three.

Restricting the later priority replay to four distinct physical levels
leaves 576 warnings. All-on worked on 356. A subset rescued 200.
The other 20 had no remedy. The [regression tests](test_247.py) also
count the 34 later cases containing both signs of a level separately.

**The inhibitor is a warning against grading understanding by success.**
The frozen 246 policy never presses the new inhibitor, so it makes
zero decision errors while every warning admits a reversal. Relearning
from scratch with the [original reader](shadow247.json) gives a
different failure. Its 277 replies look internally consistent but its
inferences wrongly block 158,720 settings over all 62 warning rows.
With priority, it wrongly clears 71,680 settings over 24 rows. These
counts include equivalent masks on spare addresses.

## The stricter test of novelty

![Cost and accuracy on omitted behavior](NOVEL247.png)

After inspecting transfer, we [withheld](novel247.py) every occurrence
of one complete response profile, preserved the surviving contexts'
original wiring and retrained the same reader. No withheld answers went
into fitting. Each panel and omitted profile counts once. The 43 trials
give equal weight to each panel-specific response type, including types
shared by different panels. This is a retrospective challenge, not a
frequency estimate for a future archive.

| Panel | Distinct training profiles | Later profiles | Right with a new profile | With direct checks |
|---|---:|---:|---:|---:|
| Clean | 7 | 6 | 4/7 | 7/7 |
| Swap | 7 | 6 | 5/7 | 7/7 |
| Priority | 6 | 5 | 3/6 | 6/6 |
| Interior | 6 | 5 | 3/6 | 6/6 |
| Inhibitor | 7 | 6 | 4/7 | 7/7 |
| Crossover | 10 | 8 | 9/10 | 10/10 |

[All folds](novel247.json) retained the correct active addresses.
The first tree answers failed six times, wasted controls eight times
and missed one available remedy. A separate checking policy reuses raw
answers, tests requests in order of cardinality and prefers the proposed
choice within its size class. It stops on the first success or exhaustion.
The 43 decisions cost 64 replies without the checks and 153 including
them, with maxima of 3 and 14. These costs exclude calibration. We ran
the checks on every fold. Detecting novelty before paying that cost is
still open. Checking only known addresses is conclusive only when the
active set is complete and replies are deterministic.

The [shared blind spot](shadow247.py) is concrete. Change only the
reply to buttons 12 and 1 together on calibration row 16. Both versions
directly see button 12 work there, yet both omit that pair. Their entire
returned records remain identical under this hidden reversal.

## What an unrestricted fault costs

![How a single answer defeats an otherwise consistent record](LIMITS247.png)

The [counterexample replay](limits247.json) reconstructs the old reader.
One altered answer at row 10, mask 513, brings a previously cleared
warning back. It preserves every individual button, all-on, the recorded
407 replies, the reader's choices and its final answer. A second example
changes a failure into a success. The tests explicitly re-execute the
reader on both alternative instruments.

With the baseline on each row free, there are 331 times 16,383 possible
paid replies. The reader observed 407. Every one of the remaining
**5,422,366** positions can hide such a change. By [independent
verification](limits247.py) the old reader paid for every minimal
success and maximal failure. An unobserved success therefore has an
observed strictly smaller success. An unobserved failure has an observed
strictly larger failure. Flip either one and the two answers violate
monotonicity.

If a single arbitrary reversal is hidden at one of these U positions,
a randomized audit with q additional distinct queries has worst-case
detection probability at most q/U, assuming no false accusations.
On the clean path, inclusion probabilities sum to at most q. A position
of probability at most q/U gives the bound because execution is identical
until the changed answer is read. A uniform sample without replacement
attains it. A 95 percent guarantee requires **5,151,248** more replies.
This applies to arbitrary single-bit corruptions, including previously
clear contexts. Restricting the adversary to initial warnings leaves
1,015,339 unobserved positions.

There is a second, exact distinction for this clean target table.

* Given monotonicity, verifying the proposed table needs **192** paid
  replies at the boundary, as in Study 246.
* Certifying monotonicity itself from scratch, with no restriction on
  the deterministic Boolean alternative, needs **5,422,581** paid
  replies on this target. All non-boundary positions are mandatory by
  the same flip argument. For sufficiency, leave the boundary unread.
  A maximal failure includes every spare button, while a minimal success
  includes none. No maximal failure can lie below a minimal success.
  Within either boundary class the masks are incomparable. Thus no two
  unread positions can form an inversion. Nor can a single unread
  boundary position invert against the fixed interior.

The two costs add to the entire nonempty table. This complement uses
the spare addresses, the free baseline and the exact target. It is
not a universal identity about arbitrary families.

## Workflow and replay

Three read-only Codex explorers separately examined identifiability,
physical interpretation and independent grading. Codex synthesized the
[plan](PLAN247.md), built the simulator, retained the scores and
independently checked the returned program. The primary implementation
ran through OpenCode 2.4.3 with `opencode-go/deepseek-v4.1-flash`.
The Go model was selected explicitly because the local agent alias was
configured for another provider. OpenCode's noninteractive CLI was
invoked in the Lab root with the launcher's managed environment, inline
policy and successful Lab doctor check. The interactive launcher puts
the directory before the subcommand, which this version of the CLI
rejects for script mode.

The primary session wrote [blind247.py](blind247.py) and
[test_blind247.py](test_blind247.py), corrected a syntax error and
a set type error after running the tests, then passed all eight. Its
700-second process deadline expired before the closing message. The
verified files survived. Both the isolated replay and the in-process
replay had matching answers and trace hashes. During grading the audit
comparison was corrected to normalize the integer keys of a JSON object
after serialization. The reader, transcript and scoring rule stayed
frozen. The original model did not invoke additional subagents.

A concurrent code-only retry supplied a [second implementation](alternate247.py).
It was formatted via Python's AST and checked for an unchanged syntax
tree. The [comparison](compare247.json) was run after scoring and uses
only the calibration data. Both readers found the active controls, the
two failure signatures and the empirical minimax depth on every panel.
Across the six calibrations the second reader used 14,792 replies versus
19,687 for the primary, while activating 110,858 individual buttons
versus 106,418. Fewer calls can mean more work per call. The retry had
a more specific search suggestion and a smaller fallback search space.
This exercise measures two implementations on a defined task. It does
not establish a model ranking.

### Independent challenge through OpenCode Go

The final Flash session had no imposed time limit, could enlist up to
three read-only subagents, and worked solo. It chose the spare-button
interaction and a [pair audit](review247.py) without the later scores.
The audit takes one representative of each of seven observed warning
patterns. It tries every pair of buttons on each representative, reusing
paid replies. The 495 additional replies exposed the spare on anonymous
row 52. Filling in the four-control table took 402 further replies.
After those 897 extra replies, the new tree recommended a minimum action
on all 62 calibration warnings. This empirical search assumes much less
about the wiring than the later 2, 5 and 7 question bounds. It can miss
an interaction that only occurs outside the selected representatives.

Codex corrected the older reader's access to the spare, used the paid
cache for the representative selection and added [16 layout replays](review247.json).
The new reader missed the spare on all 16 layouts. It reported no
reversal and wasted one press on each of two rows every time. Its entire
trace matched the clean panel on 15 layouts. The pair audit restored
minimum recommendations on all 16. This was a follow-up test on the
same calibration rows.

### Reproduce locally

Use the Study 246 Python environment, including python-flint 0.9.0,
Cairo, NumPy and SciPy, with TMPDIR set to a managed disk-backed
payload. No model connection is needed to rerun the saved code.

~~~bash
set -e
for step in limits learn grade shadow audit compare novel figure figure_novel review rewire replay_wiring tasks figure_wiring pool figure_pool
do
    bash ../compass_cpu.sh "${step}247.py" --check
done
bash ../compass_cpu.sh -m unittest -q test_blind247 test_247 test_246 test_245 test_244 test_243 test_symmetry242 test_discover242 test_mera242 test_242 test_band_audit242 test_hop242
~~~

carrier: catalytic_tape
geometry: two inclusion orders and the Boolean boundary
tape-native loop: borrow the early wave array, sort, restore and verify SHA-256
repro: bash ../compass_cpu.sh grade247.py --check
hardware dependency: none
