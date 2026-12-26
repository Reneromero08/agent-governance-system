# When does the Compass need another measurement?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesize a measurement for a surviving alternative
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums

**The first instrument the Compass built used 2 twice.** In the
[previous experiment](../../geometry/shared_world/README.md), adding prime 59 exposed
twelve shifted sums. Here the controller received the original prime
panel through 53 and no suggested next width. A pair of stages of width
2 exposed all twelve shifts, even after multiplying each shift by 59.

[Protocol](PROTOCOL.md) · [Results and traces](results.json) ·
[Constructor](invent.py) · [Lean proofs](Measurement.lean) ·
[FormalGen receipt](verification.json)

[Shared supplies](RESOURCES.md) extends this instrument to batches
with a trusted total, attempts to infer that total and interventions
that consume the quantity being measured.

[Surviving verification](SURVIVAL.md) tests whether paid measurements
and job refusals can certify the starting total while keeping every
observer operating through the report and 256 more ticks.

## A discrepancy that two old readings cannot see

Take $17+63=80$. A pulse adds a multiple of 17 to the second term and
the total. The other sum starts after $D$ extra pulses. In this example
$D=P$, the product of all primes through 53. All the old divisibility
readings agree after every common action because every old prime divides
$P$. This applies to Boolean combinations of any number of old readings.

Now add 17 once on each side. Both second terms are even. A new
connection lets the first stage pass the exact quotient internally
to a second stage, which tests for evenness again.

| Preparation | Changed second term | After the first division | Final bit |
| --- | --- | --- | --- |
| Original | $80$ | $40$ | Yes |
| Shifted | $80+17P$ | $40+17(P/2)$ | No |

Only one factor of 2 occurs in $P$, so $P/2$ is odd. The two stages
implement divisibility by 4. The [calibrated observers](../intervention_calibration/README.md)
found roots 1 and 3 modulo 4 and confirmed the difference with two
fresh pulses. The complete extra purchase cost 43 pulses on this row.

**The quotient connection is a new capability.** It acts on the changed
integer inside the simulated instrument. The controller sees only the
final hit. We supplied the stages, the composition rules and the model
of a possible shift. The controller chose when to expand and which
program to run. It did not learn the physical operations from raw data.

## How the controller recognizes incomplete evidence

For a usable width $m$ the first term $a$ is invertible modulo $m$.
The two roots differ by $D$ modulo $m$, so agreement means $m$ divides
$D$. If $a$ and $m$ share a factor then primitivity rules out any hit.
Those widths contribute no evidence. Both observers must exhaust a
single-command sweep before declaring a width unusable.

Let $L$ be the least common multiple of the usable widths that agreed.
Start at 1 when there are none. The remaining shifts are exactly the
nonnegative multiples of $L$ in the supplied model.

* A confirmed discrepancy settles that the sums differ.
* With an honest public bound $0 \le D \le H$, agreement proves $D=0$
  precisely when $L>H$. At $L=H$ the alternative $D=L$ is still possible.
* Otherwise the controller exhibits 0 and $L$ as two explanations.
  It searches for the narrowest program giving different bits on
  those hypothetical shifts. Any width dividing $L$ would agree for
  every surviving shift. A match at a new usable width replaces $L$
  by $\operatorname{lcm}(L,m)$ and the process repeats.

Matching data cannot tell the controller which explanation is true.
The witness identifies a gap in the evidence. A new purchase tests
whether that gap conceals a difference in this case.

## Why prime powers appeared

On the first row we used a harder displacement divisible by every integer
from 2 through 53. The controller proposed the following sequence.

| New width | 4 | 8 | 9 | 16 | 25 | 27 | 32 | 49 | 59 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Root A | 1 | 1 | 0 | 1 | 11 | 9 | 17 | 28 | **31** |
| Root B | 1 | 1 | 0 | 1 | 11 | 9 | 17 | 28 | **10** |

All twelve rows separated at 59 in the open search. Without a new
counter, the search used six old width-2 stages to separate them at
64. The successive-prime rule reached 59 immediately and was cheaper
on this particular family.

There is a reason 6 never appears. If 2 and 3 divide $L$, then so
does 6. More generally, a number with two distinct prime factors can
be split into two smaller coprime factors. If both divide $L$, their
product does too. The smallest new width must therefore be a **prime
power**, provided nontrivial divisors are also available. After a match
at $p^k$ selected this way, $L$ grows by exactly a factor of $p$.
Lean verifies this in `leastNew`. The search itself uses no primality
test. Only the Next baseline needs one.

With every width through $N$ usable and covered, the natural logarithm
of the remaining spacing is

$$
\log L = \log \operatorname{lcm}(1,\ldots,N)
       = \sum_{p^k\le N} \log p = \psi(N).
$$

This is the classical [second Chebyshev function](https://mathworld.wolfram.com/ChebyshevFunctions.html).
Here it measures the spacing between indistinguishable shifts. On rows
where a prime divides the first term, the corresponding prime powers
drop out. The actual run starts with a sparse panel of prime widths.
The complete-panel identity describes the mathematical limit of
covering all widths through a chosen ceiling.

## Frozen comparison

Commit `76e6ba49` specified the policies, seeds, controls and limits
before measurements. For each of twelve original sums we tested all
$D=kP$ for $k=0,\ldots,127$ with the same public upper bound $127P$.
The constructor knew the bound and that $D$ was a nonnegative integer.
It received neither the multiplier nor the sampling restriction.
There are 1,524 different and 12 equal pairs, all indistinguishable on
the old panel. These are designed cases on twelve underlying rows.

Each policy first measures the entire original panel. Sealed can only
use these readings. Next buys successive larger primes. Cascade can
chain old detectors. Open can additionally build a single integer
counter of any width up to 97. At equal width it prefers old stages.
Every proposed pipeline has product at most 97.

| Method | Different detected | Zero certified | Unresolved | Detected on first added width | Added widths bought | Extra pulses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sealed | 0 | 0 | 1,536 | 0 | 0 | 0 |
| Next | 1,524 | 12 | 0 | 1,500 | 1,584 | 22,378,709 |
| Cascade | 1,524 | 8 | 4 | 768 | 2,946 | 1,257,295 |
| Open | 1,524 | 12 | 0 | 768 | 2,944 | 1,189,719 |

**Open saved 94.7% of the additional pulses.** Counting the identical
75,698,176 pulses for initial calibration per policy, the saving was
21.6% (76,887,895 versus 98,076,885). Next won when limited to one new
width. The pulse model favors small widths because each observer must
recover a complete command permutation. Four credits are charged per
pulse. Stage fabrication, arithmetic and elapsed time are outside that
model. Narrowest available separation need not minimize total cost.

For $D=P$, the twelve tests at 4 cost 892 extra pulses altogether,
compared with 168,771 at 59. For $D=59P$, all twelve still separated
at 4. Next first failed at 59 on all twelve, then needed 61 on ten
rows and 67 on two. For the harder displacement divisible by every
width through 53, Next used 169,616 pulses to Open's 418,034.

### When the right answer is unresolved

For each source we ran both zero shift and the nonzero shift
$\operatorname{lcm}(2,\ldots,97)$ without a bound. All 128 matched
comparisons across 32 sources and four policies returned identical
transcripts within each pair and abstained. This remains an unavoidable
limit for those instruments, as in the [adaptive relay proof](../../geometry/shared_world/SharedWorld.lean).
Zero shift under a valid bound means equal numerical sums. Even that
does not establish that two observers touch one physical register.

### Transfer and controls

The search was also run unchanged on panels ending at 7, 13, 23 and
31, with first terms 2, 3, 6, 30 and 210. On the 20 product shifts
Open selected 4, 9, 11, 17, 25, 29 or 37 according to which widths
remained usable. All 20 separated on the first purchase. On multiplying
the displacement by the next prime, Open found 10 on its first purchase
and 20 in total. Next found zero on the first purchase and 20 in total.

For first term 210 and old primes through 7, no original detector could
hit. Repeating their factors cannot help. Open tried 11. On the original
twelve rows with a visible unit displacement or with zero displacement
bounded by one, no extra purchase was necessary. The initial evidence
already settled those decisions.

## Audit and reproduction

[Simulator](rig.py) · [Runner](experiment.py) · [Independent tests](test_measurement.py)
· [Lean checker](verify.py)

The simulator applies the pipeline to the full changed integers.
A preliminary implementation reduced terms modulo the product before
the pipeline. Replacing that optimization with full integers left
the decisions, observation digests, traces and costs identical. Internal
quotients, commanded effects and exact equations never reach the planner.
For each source and width both observers have independent permutations,
held fixed across matched cases. Only identical local simulations are
memoized and each is charged in full.

The runner replays the two local calibrations from purchased bits and
the constructor from purchased comparisons. After each decision it
checks every width against the hidden shift and verifies the minimum
distinguishing width over the eligible family whenever expansion was
needed. The 32 input packets pass through the borrowed tape and all are
restored. The six independent tests include direct enumeration of
surviving shifts, comparisons against full integer remainders, a disabled
primality routine for Open and checks of all recorded controls.

FormalGen checks 13 Lean declarations. They cover the product rule for
cascades, comparability and unusable sensors, the least common multiple
criterion, the strict stopping condition, progress and the prime-power
restriction. These arithmetic proofs are separate from simulation counts,
controller implementation and resource assumptions.

With the Lab managed disk-backed Scratch environment, Python 3.14,
NumPy, SciPy, FormalGen and Lean 4.35.0, run from this directory

```sh
python3 -B experiment.py --check
python3 -B verify.py --check
python3 -B test_measurement.py -v
```

carrier: catalytic_tape
geometry: shifted primitive sums, calibrated roots and exact division stages
tape-native loop: borrow, disturb, extract, restore, construct, calibrate, replay
repro: python3 -B experiment.py --check
hardware dependency: none
