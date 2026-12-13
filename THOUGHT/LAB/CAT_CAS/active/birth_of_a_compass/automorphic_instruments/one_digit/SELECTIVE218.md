# When does the selective rule lose to the shortest safe product?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh rules218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test a conditional product choice before the next wave panel
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rational tests of a rule on abstract menus
OFF-FRAME: no new spectral observations

This check follows the [218–220 registration](TRANSFER218.md)
and uses **no observations** from that band. The registered
choices and success criteria are unchanged.

## A counterexample before the test

Take seven targets with guide value 1 at every site. The first
six targets can vary within .05 parts per million (ppm) of
the guide. The last target can vary by .15 ppm. Use the same
complex disk geometry and strict 10 ppm acceptance threshold
as the [216–218 test](BAND216.md). Give two candidates the
following offsets from the guide. At all unlisted sites
these candidates agree with it exactly.

| Quantity | First site, ppm | Last site, ppm | Worst guide error, ppm |
|---|---:|---:|---:|
| Candidate at 139 | +9.91 | 0 | 9.91 |
| Candidate at 157 | 0 | −9.89 | 9.89 |
| Allowed target | 0 | +.15 | .15 |

Give all other candidates +20 ppm everywhere. Assume every
used weight through 157 is accurate. The baseline chooses
157. The selective rule keeps it because it ends below 163.
At the allowed target its worst relative error is
$10.04/(1+0.15\times10^{-6})$ ppm, which exceeds 10.
The 139 candidate passes throughout the disks. On its
first site even the upper bound $9.96/(1-0.05\times10^{-6})$
ppm stays below 10. The shortest safe rule chooses 139.
If the target equals the guide, both pass.

The [replay](rules218.py) uses the same [disk tests](disc214.py)
with exact rational inputs. The labels 139 and 157 specify
positions on the menu. The seven numbers are abstract
examples. We have no construction of a Maass state or nested
Euler products with these exact readings.

## The exact condition

Write $b$ for the minimizer of the worst error against the
guide, $e$ for the earlier of $b$ and the shortest certified
choice, and $s$ for the selective output. The selective rule
keeps $b$ unless $b=k=163$ and an earlier certified product
exists. In that case it uses the certified shorter product
with the smallest worst guide error, breaking ties toward the
earlier endpoint. Both methods always keep the fitted weights
of any retained prefix.

Let $P(n)$ mean gas success and $f$ be the first inaccurate
weight, with a sentinel above the menu if every weight is
accurate. Write $J(n)=P(n)\land n<f$. Assume that a changed
choice has a sound gas certificate. Then

$$
P(b)\Rightarrow P(s),\qquad J(b)\Rightarrow J(s)\Rightarrow J(e).
$$

When all weights below $k$ are accurate, equivalently $f\ge k$
within the hidden prefix, we can say exactly when the selective
rule falls short.

$$
J(e)\land\neg J(s)\quad\Longleftrightarrow\quad
e<b<k\ \land\ \neg P(b).
$$

If $b=k$ and $e<b$, both rules switch to certified, accurate
outputs. If $b<k$, the selective choice keeps $b$ and all
relevant coefficients are accurate. The entire question then
reduces to gas success at $b$. It follows that a valid pass
certificate for each such unchanged baseline would suffice
to preclude the gap. A prediction of the first coefficient
failure alone cannot do so. The registered test keeps its
original selection rule so this failure remains observable.

## Replay

[SelectivePrefix.lean](SelectivePrefix.lean) checks the
implications, equivalence, sufficient condition and two
scalar inequalities with the live Lean 4.35 kernel through
FormalGen. The [receipt](t218_rules.json) also records the
Python disk calculation and 20,480 selection cases, comprising
all ten baselines and all 1,024 certified subsets under two
score orderings, one with ties. Some abstract combinations
may never arise from a real guide. This is a logic and
implementation test. The [216–218 proof counts](REPLAY216.md)
are separate.

Use the [same environment](REPLAY216.md) and run
`LEAN_NUM_THREADS=1 bash ../compass_cpu.sh rules218.py --check --workers 1`.

carrier: catalytic_tape
geometry: gas uncertainty and coefficient failure affect different choices
tape-native loop: borrow, restore, test a smaller sufficient set of readings
repro: bash ../compass_cpu.sh rules218.py --check
hardware dependency: none
