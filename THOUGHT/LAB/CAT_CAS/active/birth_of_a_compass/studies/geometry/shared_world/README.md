# Can two calibrated observers tell whether they share a world?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test mutual influence between calibrated observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums

**The observers can test whether a private action on one side affects
a reading on the other.** A single register, two synchronized registers
and a meter that leaks the sender's action all produced identical
observations. Even perfect exchange left the physical implementation
undetermined.

[Protocol](PROTOCOL.md) · [Results](results.json) ·
[Lean proofs](SharedWorld.lean) · [FormalGen receipt](verification.json)

## What one bit can tell us

Start with the hidden sum $17+63=80$. Each observer's buttons have been
shuffled independently. The observers both know the addition rule. Each
uses the [paired walk](../../instruments/intervention_calibration/README.md) on local
copies to learn which button adds which multiple of 17. At prime 11
each discovers that coefficient 6 makes the second term divisible by
11. They see only the bits and their own button labels.

On a fresh preparation the sender secretly chooses between coefficients
3 and 8. The receiver guesses 8, so it commits to coefficient
$6-8=9$ modulo 11. It reads one divisibility bit after the two pulses.

| Effect reaching the receiver | Second term behind the meter | Divisible by 11 | Decoded choice |
| --- | ---: | --- | ---: |
| Sender chose 8 | $63+17(8+9)=352$ | Yes | 8 |
| Sender chose 3 | $63+17(3+9)=267$ | No | 3 |
| Neither sender pulse reaches it | $63+17(9)=216$ | No | 3 regardless |

In general the receiver knows its own root $r=-b/a$ modulo $p$. It
guesses one member $h$ of a public pair and applies $r-h$. The sender
applies $k$. A hit means

$$
b + a(k+r-h) = 0 \pmod p \quad\Longleftrightarrow\quad k=h \pmod p.
$$

The first term must be invertible. The two possible sender coefficients
must be distinct. Only the evaluator compares prediction with secret.
The receiver never gets the sender's choice or button label. The root
of the **sender** does not occur in the equation. This explains why
different initial sums can still communicate perfectly.

## What passed

Commit `53d15db5` froze the [protocol](PROTOCOL.md) before measurement.
The 32,000 presentations reuse six synthetic twin pairs in both directions
from [Coherent substitution](../../instruments/coherent_substitution/README.md). They
contain 3,200 injected substitutions. They are repeated trials on twelve
underlying rows. Randomized controller labels change by block, observer
and prime. The observers share the pulse law, meaning of the readings,
prime and public pair. Calibration data and inverse tables stay local.

Each presentation uses the three previously sampled primes. There are
eight independent simulated choices per prime in each direction with the
pair (0,1) and eight more with random pairs excluding 0 and 1. Both
directions must decode all 48 bits to pass a phase. The last column
requires three matching local roots and perfect decoding of all 96 bits.

| Implementation | All roots match | 0 and 1 | Other pairs | All tests |
| --- | ---: | ---: | ---: | ---: |
| One shared sum | 32,000 | 32,000 | 32,000 | 32,000 |
| Isolated identical copies | 32,000 | 0 | 0 | 0 |
| A reaches B only | 32,000 | 0 | 0 | 0 |
| Previous action forwarded | 32,000 | 0 | 0 | 0 |
| Only 0 and 1 forwarded | 32,000 | 32,000 | 0 | 0 |
| Two synchronized copies | 32,000 | 32,000 | 32,000 | 32,000 |
| Synchronized with a hidden displacement | 32,000 | 32,000 | 32,000 | 32,000 |
| Relay starting B on the reported equation | 28,800 | 32,000 | 32,000 | 28,800 |
| Isolated sums with a leaking meter | 32,000 | 32,000 | 32,000 | 32,000 |

There were no calibration abstentions. A fully isolated receiver decoded
1,535,544 of 3,072,000 bits correctly (49.99%). The one-way channel passed
both phases in the forward direction on all 32,000 presentations and
in reverse on none. On the 3,200 changed equations in the reported-row
condition, the observers exchanged every bit correctly while disagreeing
on at least one local root.

When the receiver has no information about the current independent fair
bit, fixing its other inputs leaves exactly one perfectly guessed word
of length $n$, even if past bits are revealed. The chance of passing one
phase in full isolation is $2^{-48}$ under these assumptions. Disclosure,
predictable choices or a side channel invalidate that calculation. Here
the draws are reproducible pseudorandom streams. This is a controlled
simulation, with no claim of cryptographic secrecy or robustness to noise.

## What an extra prime can settle

Let $P$ be the product of the primes through 53, equal to
32,589,158,477,190,044,730. Instead of giving B the original $(a,b,c)$,
give B the different sum $(a,b+Pa,c+Pa)$ and forward all pulse effects
between the copies. The offset $Pa$ survives every common update. Every
permitted divisibility bit agrees because the queried prime divides $P$.

At the withheld prime 59 the offset in coefficient units is
$P \bmod 59=15$. With new independent button labels and a fresh local
calibration, the roots for the first row were 31 and 16. **All 12
shifted pairs separated and all 12 identical controls matched.**
The main experiment hid ordinary reports and capped exponents. A
comparison of full integers or other support data is outside this test.

There is a precise order to the quantifiers. For each fixed finite tree
of adaptive measurements, take a multiple of every modulus anywhere
in the tree. Even the branches never visited have been included. A
shift by that many copies of the first term is invisible throughout.
This gives arbitrarily distant examples. If the protocol includes 59,
a displacement of $59P$ hides from it too. If the displacement has
already been fixed at $P$, prime 59 can expose it. The proof does not
supply one unequal pair immune to every possible new prime.

There is a second limit. At zero displacement two separate synchronized
copies remain indistinguishable even with unrestricted moduli. The
simulated leaking meter achieves the same replies on the frozen
two-pulse trials while the receiver's actual divisibility bit differs
from the display **1,536,456 times**. The physical state of the
receiver never receives the sender's pulse in that control.

The shared, synchronized, shifted and leaking-meter implementations
returned identical paid records across the run. Their common SHA-256
is `8e9ea62915a14615b8f69490503aff89ac572f7258651cf94e2d2bd73b142eae`.
The program also checks the matched observations directly. The general
adaptive proof covers the synchronized and shifted registers. The
leaking-meter result is specific to the tested interface.

## Scope and cost

[Complementary observers](../complementary_observers/README.md) showed
why pairing observations matters. [Independent routes](../../instruments/independent_routes/README.md)
distinguished shared controls from attachment to the task. Here the
observers calibrate independently and communicate by changing a sum.
The experiment grants a joint trial in addition to the local copies.
A successful exchange is evidence of a path from action to reading,
conditional on the private choices. Attributing that path to one
physical object requires an additional assumption or observation.

Per shared condition, 96,000 prime jobs involved 192,000 local
calibrations. Local search cost 489,555,268 pulses and 246,474,992 bits.
The exchanges added 6,144,000 pulses and 3,072,000 bits. The stipulated
price of four credits per pulse gives 1,982,797,072 credits. The separate
prime-59 check cost 254,329 pulses and 127,711 bits. Identical local
simulations are memoized with full charges. The same 320 borrowed tape
blocks were restored and checked against the earlier ledger.

## Verify offline

[Observer](observer.py) · [Simulator](bench.py) · [Run](experiment.py) ·
[Tests](test_shared.py) · [Proof checker](verify.py)

From this directory in the Lab managed disk-backed Scratch environment,
with Python 3.14, NumPy, SciPy, FormalGen and Lean 4.35.0, run

```sh
python3 -B experiment.py --check
python3 -B verify.py --check
python3 -B test_shared.py -v
```

FormalGen checks 12 Lean declarations. The main results are
`decodeExact`, `isolatedUnique`, `isolatedExists`, `shiftedHit`,
`adaptiveRelay`, `exactRelay` and `finiteAlias`. Adaptive plans may
restart, apply labels from either side and query either term with a
positive modulus, taking a different branch after each bit. Fixing a
random tape specifies one such plan. The numerical counts and Python
implementation are checked separately. The independent tests include
every permutation and hidden root through prime 5, both bit choices
under each receiver guess, and a displacement that hides from 59.

carrier: catalytic_tape
geometry: primitive sums with two independently permuted sets of pulse labels
tape-native loop: borrow, disturb, extract, restore, calibrate, challenge, replay
repro: python3 -B experiment.py --check
hardware dependency: none
