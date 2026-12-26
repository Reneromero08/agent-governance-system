# What can the Compass learn from anonymous buttons?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums

**A reference comparison and a complete cycle let the Compass discover
which buttons it needs.** On the panel of 96 hidden widths from 2 through
97, it retained 35 buttons. Those were precisely the prime powers. It
learned to reconstruct the other 61 from pairs of readings. When it
could choose its own calibration length, it used 98 rows. Each button
had returned to its starting value at least once.

[Active sweep](sweep.json) · [Pulse experiment](pulses.json) ·
[Cost comparison](reuse.json) · [Lean result](Sweep.lean) ·
[FormalGen receipt](pulse_verification.json)

## The distinction that matters

In the [previous search](../new_measurements/README.md) the controller
could build divisibility tests from integer stages. Here the central
[learner](learner.py) sees only rows of bits. The simulator independently
shuffles the buttons and flips their polarities on each device. Behind a
button of width $m$ is the question of whether $m$ divides the displacement
$D$. The learner receives neither number. It does have matched rows,
stable wiring and a search over Boolean functions of two inputs.

For example, after undoing the private flips, button 6 agrees exactly
when both 2 and 3 agree. But consider shifts 4 and 8. **Only button 8
changes.** Removing it from the panel loses that distinction, even if
one can combine every other reading in any way. The same witness works
at every prime power $p^k$, using shifts $p^{k-1}$ and $p^k$.

The 35 buttons are necessary for a **fixed** set that recovers every
output on every shift. On an individual shift, seeing agreement at 8
also settles 2 and 4. The adaptive controller can skip those queries.
It learns which buttons are essential and which replies force others.
It never has to assign the numerical name 8 to a button.

## A stopping rule the observer can execute

[Protocol](SWEEP.md) · [Controller](active.py) · [Runner](sweep.py)

Start with a preparation compared to itself. Advance one preparation
by one step at a time. Stop once every button has individually returned
to its reference reading at least once after the start. A simultaneous
return is unnecessary. Shuffle the resulting rows before fitting.
For each possible pair of inputs, look for any two-input truth table
with all four combinations observed and both inputs relevant. Keep the
buttons with no explanation. Compute the remaining buttons in dependency
order. Refuse to compile ambiguous or constant columns and unresolved
cycles. On the retained buttons, use missing joint outcomes to decide
which purchases can be skipped.

The [sweep](sweep.json) used eight fresh wirings of each panel. All 40
recovered the exact fixed set and pair relationships. The evaluator
audited 2,216 gates and 1,680 directed implications across the 40 plans.
All were valid for every shift. Each test required a correct prediction
of the entire row using only purchased answers.

| Underlying widths | Buttons | Calibration rows per device | Exact test rows | Test purchases |
| --- | ---: | ---: | ---: | ---: |
| 2 through 31 | 30 | 32 | 4,096 / 4,096 | 57,365 |
| 2 through 97 | 96 | 98 | 4,096 / 4,096 | 121,400 |
| Replace 94 by 101 | 96 | 102 | 4,096 / 4,096 | 124,733 |
| 2 through 127 | 126 | 128 | 4,096 / 4,096 | 149,873 |
| Replace 94 by 211 | 96 | 212 | 4,096 / 4,096 | 124,740 |

Tests mix 256 random exponent profiles and 256 ordinary integers per
device, excluding calibration patterns. Sampling permits repeats.
On the main panel, 9,408 calibration bits replace 196,608 in the earlier
designed sample, a reduction of 95.2%. A controlled advance is additional
experimental access. This comparison concerns calibration bits alone.

**Three controls separated three failure modes.**

* Stop one step early. Every device discarded one essential button.
  There were 5,532 wrong rows. On seed 922000, through step 96 the
  conjunction of 69 and 24 perfectly mimics 97. At 97 it fails.
* Drop the initial reference. All 40 fixed sets stayed correct, yet
  false implications caused 19,860 wrong rows. For example 2 and 49
  never fire together on shifts 1 through 97. They do at 0 and 98.
* Advance by two. Button 2 never changes. Every fit abstained.

### Why the sweep works

For the ideal simulator, the first return of button $m$ occurs at
$m$. Once the last button returns, the sweep contains the rows for
0, 1 and every hidden width. For any two buttons $u,v$, the rows at
$0,1,u,v$ cover **every possible pair of replies**. Some coincide if
one width divides the other. This makes inference from absent pairs
safe under these assumptions.

There is also a constraint on a fitted gate. Suppose the reading at $m$
is a function of two distinct other buttons. At step $m$ both inputs
must fire. Otherwise either row 1 or the row at the one firing input
has the same input pair and a different output. So both inputs divide
$m$. Their least common multiple is at most $m$, was visited by the
sweep, and gives the same input pair. Button $m$ must fire there, forcing
$m=\operatorname{lcm}(u,v)$. Such a fit transfers to every shift.
For panels containing all nontrivial divisors, every mixed width has
an explanation using two smaller coprime factors. The prime powers
have none.

The [independent audit](audit.py) checks frozen programs with the
wiring revealed only to the evaluator. For any local truth table,
take the least common multiple of all widths required to fire, using
1 for an empty set. A pattern is feasible exactly when none of the
widths required to miss divide this number. This gives a witness for
every possible pattern, even if the original shift was zero. Checking
every local rule and the order of dependencies avoids enumerating an
enormous common period.

## Finding a usable step with shuffled commands

[Protocol](PULSES.md) · [Local search](pulse.py) · [Apparatus](pulse_test.py)
· [Results](pulses.json)

Each local observer can reset a simulated primitive sum and try a word
of commands. It sees a hit or a miss. The tray has one command for each
residue, in unknown order. Its size is visible locally. The central
learner sees only the comparison bits. There is no marked unit command.

Find a single command that hits. After this anchor, try repeating another
command until a hit recurs. Accept a step only when its first return
takes the entire tray length. For hidden effect $g$, a hit after $t$
repetitions means $m$ divides $tg$. A full cycle makes this equivalent
to $m$ dividing $t$. **Different detectors can use different commands
and still agree on what step count means.**

On the twelve earlier primitive sums, the local search found a usable
step on all 1,050 live detectors. The other 102 had no single hit.
The broken tray with only even effects was correctly refused. Taking
the first command blindly produced 426 short cycles and 24 abstentions.

After fitting, the controller bought 692 of 2,100 available readings
and predicted every remaining bit correctly on the 24 historical tests.
Each sum was tested at $P$ and $59P$, for $P$ the product of primes
through 53. These are repeated workloads on twelve sources. This arm
uses one stable tray per detector on reset copies of both preparations.
The [earlier paired test](apparatus.json) used two independently wired
observers and a simulated rich calibration. It got 24/24 using 704
deployment comparisons after 1,152 screening comparisons. Its pulse
costs use a different interface.

### When does reuse pay?

[Protocol](REUSE.md) · [Replay](reuse.py) · [Cost ledger](reuse.json)

Discovery already bought a complete cycle for every accepted command.
Under the stable additive model, repeating the recorded cycle supplied
the same calibration rows, plans, ordered purchases and answers as a
fresh sweep. Exact-word reuse requires only identical queries to be
repeatable. Cycle extension also assumes periodicity.

| Approach | Setup pulses | First batch with lower total pulse count than scanning |
| --- | ---: | ---: |
| Full scan after finding anchors | 31,412 | Baseline |
| Discovery and a fresh sweep | 7,107,604 | 5,026 |
| Reuse identical words only | 5,353,622 | 3,780 |
| Extend purchased cycles | 2,014,054 | 1,409 |

A batch is 24 fresh deployments at the measured mix and cost, with
the same calibration still valid. Full scans cost 2,100 pulses per
batch. The learned plans cost 692. Break-even assumes the same average
saving of 1,408 per batch. The 1,408 held-out audit pulses are evaluator
costs and excluded from deployment. On the single measured batch the
full scan was much cheaper overall. Local computation, memory, resets
and elapsed time are outside the pulse model.

**A limitation applies to every method that skips a detector.** For
each of the 24 deployments the evaluator chose one unqueried detector
and swapped two command effects after calibration. That changed its
answer while leaving the entire paid transcript and prediction unchanged.
These are constructed counterexamples, with no estimated fault rate.
The next question is how much checking buys useful protection against a
specified class of changes.

## How the passive learner failed

[First protocol](PROTOCOL.md) · [Results](results.json) ·
[Challenge](CHALLENGE.md) · [First follow-up](challenge.json) ·
[Repeat](repeat.json) · [Rule audit](audit.json)

On eight devices with 2,048 independently varied exponent profiles each,
the original passive learner recovered all 35 prime powers and 23
relationships on every device. It got 4,656/4,656 rows, including
withheld witness pairs. The adaptive planner paid 137,378 readings,
against 138,757 for simple order with the same implications and 162,960
for the fixed set. Most of the adaptive saving comes from propagating
answers. Shuffling each column independently preserved its frequency
but forced all 96 purchases. Replacing 94 by 101 raised the learned
basis to 36 on all eight replacement devices.

On just 96 rich training rows, seven devices abstained and the remaining
device produced 28 wrong predictions. The active sweep changes which
rows the observer sees. Its success at 98 rows on the main panel gives
no comparable guarantee for 98 random examples.

Ordinary random integer calibration found the correct fixed set but
gave 2,222 errors on the same 4,656 tests. A rare combination could
simply be missing. On sixteen new devices, an exact permutation
[screen](screen.py) eliminated 4,508 errors. Deliberately omitting
joint hits at 17 and 19 still fooled it. Buying extra readings from
a broader population corrected all 1,108 of those errors. Ordinary
probes left 819.

The first follow-up reused some random stream seeds across different
roles on neighboring devices. Within each device the test patterns
were held out. A second run with separate streams repeated the result.
The screen eliminated 4,476 ordinary errors. With censored calibration
the screen left 1,155 errors, ordinary probes left 786 and broad probes
left zero. One corrected Uniform device omitted the safe implication
from 64 to 2. Following the learned links through 4 restored the last
edge with no change in its purchases. This [retrospective check](sweep.json)
distinguishes a complete explanation from a correct prediction.

## Proof and reproduction

[Blind.lean](Blind.lean) covers the fixed basis and audit witnesses.
[Sweep.lean](Sweep.lean) proves the stopping criterion, pair coverage,
transfer of fitted gates, recovery on divisor-closed panels and the
specific early-stop counterexample. [Pulse.lean](Pulse.lean) proves
the period test and transfer from a full cycle. The cumulative FormalGen
run checks 34 Lean declarations including 13 earlier arithmetic results.
It verifies the mathematical implications. The implementation, random
draws, costs and measurements are checked separately by replay and tests.

From this directory with the Lab managed disk-backed Scratch environment,
Python 3.14, NumPy, SciPy, FormalGen and Lean 4.35.0, run

```sh
python3 -B experiment.py --check
python3 -B apparatus_test.py --check
python3 -B challenge.py --check
python3 -B verify.py --check
python3 -B audit.py --check
python3 -B sweep.py --check
python3 -B verify_sweep.py --check
python3 -B pulse_test.py --check
python3 -B verify_pulse.py --check
python3 -B reuse.py --check
python3 -B test_blind.py -v
```

The [tests](test_blind.py) include complete periods on small panels,
all 71 nonempty divisor-closed subpanels through 9, every command
permutation through size 6, deliberately corrupt programs and exact
break-even checks. The conclusions concern this simulated divisibility
family and the stated operations. They do not establish that arbitrary
observers learn the same representation.

carrier: catalytic_tape
geometry: anonymous binary partitions of shifted primitive sums
tape-native loop: borrow, disturb, extract, restore, learn, query, replay
repro: python3 -B experiment.py --check
hardware dependency: none
