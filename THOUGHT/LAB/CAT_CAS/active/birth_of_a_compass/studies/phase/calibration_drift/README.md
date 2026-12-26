# How long can a changed detector stay unnoticed?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums

**The Compass got every scientific answer right while 322 of 576 changed
detectors remained unrepaired.** In this simulation a correct answer
can coexist with a stale instrument. The observer needs a separate
policy for checking the parts of the instrument its decisions rarely use.

On a fresh test, the learned dependency graph let the observer set a
deadline of **18 decisions** on a 96-detector panel. Four additional
reference checks per decision sufficed. Across all twelve panels it
repaired all 576 changes by the corresponding deadline, with 4,608
correct logical predictions. The longest observed delay was 18.

[Renewal bound](SPEED.md) · [New timing results](speed.json) ·
[Lean proofs](Renewal.lean) · [FormalGen receipt](verification.json)

## What was measured

This follows the [anonymous pulse experiment](../../instruments/blind_refinement/README.md).
The local observer can reset a simulated primitive sum and choose a
command on an unlabeled tray. One stored command, the anchor, originally
gave a hit at zero displacement. A task tests that same command after
an unknown displacement. A change swaps its effect with another command.

Two targets are different.

* **Logical row.** What should each detector say under correct calibration?
  Confirming or replacing an anchor suffices to restore its meaning
  on every displacement. The Compass can combine verified readings
  to predict the whole logical row.
* **Literal row.** What would every old command actually say right now?
  An unexamined detector can change with no change in the paid history.
  In the one-tick controls a swapped, skipped detector changed the literal
  row on every one of twelve devices while the paid histories stayed
  identical. Persistent faults are necessary for the renewal guarantee.

The central observer sees anonymous bits with private polarities, the
learned Boolean rules, and the outcomes of requested checks. Only a
local observer sees its tray. It can recheck the known reference
and, on failure, search the remaining commands for a hit. A repair
replaces the single anchor used on tasks. It does not certify other
commands or recover the old permutation.

Every task, reference or search pulse costs one. Tests use the actual
integer preparations and pulse effects. Each policy is replayed from
the answers it purchased. The setup reproduces the borrowed tape
calibration and verifies the frozen gates before deployment. The
evaluator keeps true shifts, wiring, changed commands and score
information outside the policy.

## Where 18 comes from

Let $n$ count live detectors, $c$ count connected components of the
implications between essential readings, and $b$ be the extra reference
checks allowed per decision. A valid Boundary decision checks at least
one sensor in each component. The guaranteed window for that policy is

$$
W=\max\left(1,\left\lceil\frac{n-c}{b}\right\rceil\right).
$$

On the full panel, the 35 essential readings form 25 independent
components. Once the wiring is revealed, these are exactly the 25
primes through 97 with their successive powers. Each component
describes how far along one chain the task goes. The observer counts
the components before seeing any arithmetic labels.

**Upper bound.** Timestamp every confirmed or repaired anchor. After
the current decision, at most $n-c$ detectors still need attention.
Each has a deadline equal to its last check plus $W$. For each horizon
$h$ count the outstanding deadlines due by $h$ ticks from now. Call
that number $D(h)$. At most $bh$ can be covered after today through
that horizon. Check the largest positive deficit $D(h)-bh$ now, earliest
deadlines first. Zero is allowed. This keeps every nearer deadline
feasible. At the far end the count is at most $n-c\le bW$. The same
argument applies at the next decision, even when its compulsory checks
hit a different set.

**Lower bound.** Repeat the task at displacement 1. The Boundary
policy checks the same $c$ essential sensors each time. No other
sensor earns a compulsory reference check. In 17 rounds on the full
panel the extra slots can reach at most $17\cdot4=68$ of the remaining
71. A skipped detector can have a different anchor that still misses
on this task but fails on the reference. The [paired replay](speed.py)
constructs such a change. Even the ordinary task purchases cannot
reveal the change before the reference is checked.

This is a worst-case bound under this accounting. It concerns the
Boundary decision rule with a separate budget for extra reference
checks. A different interface, free tests or a different allocation
of compulsory checks would require its own bound. The additional
budget excludes the search pulses triggered by failures.

| Extra checks per decision | 1 | 2 | 3 | 4 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full panel deadline | 71 | 36 | 24 | 18 | 12 | 9 |

All 72 device and budget combinations admitted a hidden change through
$W-1$ decisions. On each, the changed instrument was repaired on decision
$W$. All 3,752 complete windows in the repeated-input control had full
coverage. These are explicit worst-case examples chosen after inspection
of a clean run.

## Measuring the cost of earlier detection

[Protocol](SPEED.md) · [Clock](deadline.py) · [Runner](speed.py) ·
[Evidence](speed.json)

The first stream used periodic bursts. Here every fresh device had
48 distinct randomly timed persistent changes at distinct detectors.
Each policy ran on the same 384 displacements per device alternating
ordinary integers with random prime-exponent profiles. A delay includes
the decision on which the change first occurred. Every method repaired
all 576 changes and got all 4,608 rows right.

| Policy | Mean delay | Longest delay | Extra reference checks | Search pulses | All deployment pulses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint, 24 decisions | 8.10 | 24 | 10,347 | 14,712 | 269,602 |
| Boundary, 24 decisions | 8.20 | 24 | 10,453 | 14,712 | 269,895 |
| Boundary, learned window | 5.88 | 18 | 15,602 | 14,712 | 275,033 |

Holding the buyer fixed, the shorter deadline cut mean delay by
**28.3%** with **1.9%** more deployment pulses. It used 5,149
additional monitoring checks. No rolling window missed a detector.
The learned windows were 10, 17 or 18 decisions according to the
panel. The twelve initial calibrations separately cost 1,957,793
pulses. The timing result alone does not establish a net setup saving.

### The earlier burst test

[Protocol](RENEWAL.md) · [Schedulers](renewal.py) · [Stream test](stream.py) ·
[Evidence](streams.json)

Six detectors changed at once every 48 decisions. The five monitoring
rules all used the Joint logical decision, and all got every row right.
Every method was also run on paired stable streams with zero repairs.

| Monitoring rule | Repaired by 24 | Still stale at end | Additional checks | Deployment pulses |
| --- | ---: | ---: | ---: | ---: |
| None | 232 | 322 | 0 | 249,032 |
| Four random | 496 | 5 | 18,432 | 276,670 |
| Fixed rotation | 576 | 0 | 11,947 | 270,271 |
| Four oldest | 576 | 0 | 18,432 | 276,769 |
| Deadline | 576 | 0 | 10,362 | 268,706 |

The deadline rule saved 43.8% of extra checks and 2.9% of total pulses
relative to four oldest. Oldest repaired faults faster, averaging
5.32 decisions versus 10.99. Fixed rotation averaged 7.86. The onset
alignment makes the independently timed follow-up important.

## How to certify the logical answer

[First protocol](PROTOCOL.md) · [One fault](guard.py) · [Initial results](results.json)
· [Stronger protocol](CERTIFICATE.md) · [Certificates](witness.py) ·
[Stress test](certify.py) · [Matched results](certified.json)

**One change.** The original buyer pays for some essential buttons.
List every feasible alternative row differing on one purchase. A
reference check of that purchase or a task reading at a different
disputed sensor rules the alternative out if it agrees. With one
changed sensor, both cannot be unreliable. An exact minimum cover
of the alternatives can reuse the same check several times.

Across 3,660 matched clean and single-change cases, the original buyer
made 765 errors. Checking every purchase and the one-change cover
both made zero. The latter used 195,739 pulses compared with 221,753
for checking every purchase. On 4,095 pairs of changes the one-change
policy produced **416 wrong rows**. Its first error involved two bad
purchases. After repairing the first it trusted the second.

**Arbitrary stable changes.** In each component, list the feasible
assignments. Identify the essential bits that could change alone.
Call those bits pivots. Check that their values uniquely determine
the component. A confirmed anchor makes its reading trustworthy
for the current task. Two policies use this fact.

* Boundary confirms the pivots. For example, knowing that 8 fires
  and 16 misses also determines the rest of that chain.
* Joint also considers unused outputs. A verified positive 30 can
  establish 2, 3 and 5 together. A new observation with its reference
  costs two pulses. Confirming a previously bought answer costs one.
  The policy minimizes the cost of separating every adjacent alternative.
  It then checks backward through the truth tables that the chosen
  answers actually force all the pivots, falling back to Boundary if
  this implication fails.

If verified evidence contradicts the tentative answer, finish with
Guard, the ordinary adaptive buyer that verifies each purchase before
using it. No other purchase is assumed healthy just because a repair
succeeded. The price bound applies to added verified measurements on
a clean provisional path. It does not optimize the original buyer or
the subsequent repair process.

Guard, Boundary and Joint each got **10,827 of 10,827 logical rows**
on the combined test. This includes the earlier cases, their two-fault
stress test, and a new matched bank. On the new bank the extra
measurements sometimes cost more than verifying every purchase
from the start.

| Fresh bank, 768 cases each | Guard pulses | Boundary pulses | Joint pulses |
| --- | ---: | ---: | ---: |
| Clean | 42,796 | 40,686 | 40,655 |
| Two changed | 52,911 | 51,371 | 51,372 |
| Eight changed | 85,476 | 85,693 | 85,774 |
| Every live tray changed | 486,612 | 508,266 | 508,637 |

### What remains assumed

The instrument must support reliable resets to the original reference.
A tray always contains a permutation of all command effects. A changed
tray remains fixed during a decision. All changes in the monitoring
test persist until found and involve the active anchor. Reference and
task preparations, detector sensitivity and polarity are stable.
The trials reuse twelve underlying sums, with fresh sampled commands
and shifts. They do not estimate an external fault rate.

The next question is whether the observer could tell that **the
reference itself had changed**. The current procedure would interpret
a failure at the reference as evidence about the command. A second
independent preparation or a test of their relationship could separate
those explanations.

## Verification

[Lean](Renewal.lean) · [FormalGen](verify.py) · [Kernel receipt](verification.json)
· [Independent tests](test_drift.py) · [Pulse harness](bench.py)

Lean verifies 17 declarations here, rechecking 13 earlier arithmetic
results. They cover reference validity, conditional soundness of the
logical checks, capacity and earliest-deadline scheduling on sorted
lists, and the count of unchecked detectors before the bound.
The formal statements expose their hypotheses. The kernel does not
certify the Python program, sampling procedure or numerical totals.

The nine independent tests compare every possible measurement subset
against the selected prices on small panels, exercise every static
fault pattern on two panels, and enumerate 3,099 feasible short
calendars. The fact that an altered command happens to produce a
correct task reading is tested separately from a healthy command.

Run in this directory using Lab managed disk-backed Scratch, Python
3.14, NumPy, SciPy, Lean 4.35.0 and FormalGen.

```sh
python3 -B experiment.py --check
python3 -B certify.py --check
python3 -B stream.py --check
python3 -B speed.py --check
python3 -B verify.py --check
python3 -B test_drift.py -v
```

carrier: catalytic_tape
geometry: nested and composite predicates in anonymous panels
tape-native loop: borrow, disturb, extract, restore, predict, challenge, repair, replay
repro: python3 -B experiment.py --check
hardware dependency: none
