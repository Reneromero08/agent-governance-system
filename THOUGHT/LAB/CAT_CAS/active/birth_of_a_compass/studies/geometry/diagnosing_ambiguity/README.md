# When is a missing difference evidence of a symmetry?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B benchmark.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 select an instrument under ambiguous evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact model with a supplied sensor law

**One negative reading is insufficient when one detector may silently
fail. Two carefully chosen negative readings suffice in this model.**
The [registered experiment](PROTOCOL.md) at `0fad7ddc` hides the diagnosis,
axis labels, reference order and detector fault. The [observer](observer.py)
knows how the comparisons behave, how much they cost and the fault bound.

## Three ways to see the same number

Take the [divisors of 210](../divisor_tesseract/README.md). Compare axes
(2,3) and (2,5). Each reading is one when the two prime factors move
in the same direction. Display only the sum. In these clean examples
both references display **1** every time.

| Alternatives | Retained readings | Action chosen | Cost |
|---|---|---|---:|
| 6 or 10 | (1,0) and (0,1) | Reopen the ordered pair | 0 |
| 6 or 42 | (1,0) and (1,0) | Compare the fourth axis with a known one | 1 |
| 6 or 35 | (1,0) and (1,0) | Verify two misses, then buy one sign | 6 |

When both retained bits agree, the first three occupations must have
either all changed or all stayed fixed. Since the states are different,
only three possible changes remain. Flip the first three, flip the last,
or flip all four. A comparison connecting the fourth axis to any of the
first three detects either partial flip. A single stuck detector could
conceal that distinction. Two different such detectors cannot both be
stuck under the stated bound. After two misses only complementation survives.

This also proves a worst-case cost of six for a policy required to certify
the need for a signed sensor before buying it. At least two comparisons
are necessary to rule out a single fault and the sign costs four by
design. All absolute log differences are unchanged by sending every
divisor $d$ to $210/d$. The verifier also checks the exact unsigned
ratios for every nonempty axis toggle on all 120 divisor pairs. Exactly
eight complementary pairs survive.

## What the observer actually did

Of 14,400 ordinary presentations, 9,600 already had distinct displays.
The other **4,800** split into 1,920 recoverable from the original order,
1,920 requiring more unsigned evidence and 960 requiring a sign.
Among the **3,360** cases where both displays read 1, the counts were
1,920, 960 and 480. All three causes really occur behind that one display.

| Policy on the same 4,800 ties | Correct diagnoses | False symmetry calls | Abstentions | Correct identifications out of 9,600 possible |
|---|---:|---:|---:|---:|
| Ranked comparisons, six units | 4,800 | 0 | 0 | 9,600 |
| Ranked comparisons, one unit | 3,449 | 0 | 1,351 | 6,898 |
| Assume perfect detectors, six units | 4,409 | 175 | 216 | 9,168 |
| Random order, six units | 4,800 | 0 | 479 | 8,642 |

The full policy used 4,231 extra unsigned channels and 960 signed ones,
8,071 units total or 1.6815 per tie. It fixed the channel before observing
the test state. The evaluator tried both possible states and counted
abstentions against coverage. Random order diagnosed every case but ran
out of money for the sign 479 times. Assuming perfect detectors could
still identify a state with a sign after misdiagnosing the cause.

## Deliberately violate the assumption

Collapse every new unsigned channel to reference A. On 960 ties the
one-fault policy made **190 false symmetry calls**, correctly diagnosed
576 and abstained on 194. Allowing unrestricted silent failures removed
all false claims. It reopened the ordered bits on 384 and abstained on
the remaining 576. This conservative action follows the rule requiring a
certificate before intervention. An agent allowed to spend on a sign
speculatively would face a different optimization problem.

The [tests](test_observer.py) construct two worlds with identical
transcripts. A broken bank comparing 6 and 42 can imitate a working
bank comparing 6 and 35 on every ordinary button. No inference from
those readings alone separates these worlds. A plateau by itself
cannot certify a symmetry.

These are repeated presentations of 120 pairs with seeded relabelings.
The policy was programmed with the measurement law. The result measures
what that knowledge permits under specified failures. The
[160–170 spectral trial](../../../automorphic_instruments/spectral_160_170/PROTOCOL.md)
separately tests whether reinterpretation and selective purchases help
when there is no such symmetry certificate.

## Replay

Run these from this folder with Python, NumPy and SciPy. The benchmark
replays decisions using only the observations each policy requested.
It checks 17,280 tape restorations including the extra broken-bank runs
and compares the full [results](results.json) and decision digest.

    python3 -B benchmark.py --check
    python3 -B test_observer.py

carrier: catalytic_tape
geometry: binary differences left compatible by observations and bounded faults
tape-native loop: borrow, restore, compare, select a channel, verify both states
repro: python3 -B benchmark.py --check
hardware dependency: none
