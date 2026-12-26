# Coherent substitution

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 locate the boundary of a coherent observation failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: ordered sums with a stipulated actuator and support sensor

**A change that reaches the underlying sum can expose a false report.**
When the substitute also determines the effects of every change, an
honest world producing that same report has an identical transcript.

[Protocol](PROTOCOL.md) · [Run](results.json) · [Follow-up](followup.json) ·
[Lean development](../../inquiry/selective_resolution/Resolution.lean) ·
[FormalGen receipt](../../inquiry/selective_resolution/verification.json)

## One example

Consider the true sum $17+63=80$ and the report $17+5103=5120$. They
have the same prime factors by term and agree on each exponent up to
level two. The report is a valid primitive sum. Repeating arithmetic
finds no error.

Ask the actuator to add twice the first term to the other two terms
and then ask whether 11 divides the new second term.

| What the actuator reaches | New sum | Divisible by 11? |
| --- | --- | --- |
| The reported substitute | $17+5137=5154$ | Yes, $5137=467$ times 11 |
| The underlying sum | $17+97=114$ | No |

The Compass chose two from the report alone. It never saw 63 or 97.
One disagreement justifies withholding the report, subject to the
calibration assumptions below. It does not reconstruct the true sum.

## What the intervention buys

Let $(a,b,c)$ denote truth and $(A,B,C)$ the proposed equation. On a
copy of the preparation the actuator performs the integer shear

$$
(a,b,c) \mapsto (a,b+ma,c+ma).
$$

The order, addition and coprimality survive. A single support bit says
whether prime $p$ divides $b+ma$. Using a prime absent from $ABC$, the
Compass chooses $m=-B A^{-1} \pmod p$ so the report predicts yes.
Cross multiplication gives an exact criterion for a missed substitution

$$
p \mid (aB-Ab).
$$

The determinant is nonzero for distinct normalized equations. A prime
dividing any original term always divides this determinant when term
supports agree. Such a prime cannot distinguish the equations with any
coefficient in this test. An unused prime can also be blind. If it
separates, the two equations have different roots in the coefficient
field. A random coefficient then finds one of two residues out of $p$.
The targeted coefficient always finds one.

The intervention requires an actuator that reaches the underlying state
**before** substitution and a support bit that stays faithful to that
changed state. It may reuse the sensor's public support channel even
when all its finer exponent readings share a bias. The simulation
models this channel by divisibility on the transformed input. It grants
a specific way of obtaining information about truth. It supplies no
evidence that a physical apparatus has this property.

## Frozen test

Commit `ed88a5e4` froze the comparison before evaluating it. The exact
[Budgeted Trust](../../memory/budgeted_trust/README.md) cohort has 32,000
presentations, 3,200 substitutions, 28,800 clean cases, 16 seeds and just
six distinct cap-two pairs in both directions. These are repeated
synthetic trials. A substitution changes two exponents together. Every
full ordinary record remains a valid sum. The policy gets the proposed
equation via the existing selective rule, with no access to the true
row or the alternative.

Each case starts with one ordinary purchase. An extra bit costs four
credits. For a shear the same price includes one actuator action.
This is an assumed price, excluding message length, computation and
hardware cost. Each case has its own question limit. Stop on the first
contradiction. No method made a false alarm in the frozen run.

The primary condition lets the actuator reach truth while the original
and secondary exponent sensors share the substitute. The targeted plan
won on each seed at one question. Its detection rate was **92.78%**
versus **7.50%** for random coefficients on the same shuffled primes.

| Questions allowed per case | Directed detections | Accepted wrong | Random detections | Directed actions | Directed extra credits |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 3,200 | 0 | 0 | 0 |
| 1 | 2,969 | 231 | 240 | 32,000 | 128,000 |
| 2 | 3,189 | 11 | 428 | 61,031 | 244,124 |
| 4 | 3,200 | 0 | 832 | 118,642 | 474,568 |
| 8 | 3,200 | 0 | 1,363 | 219,515 | 878,060 |
| 16 | 3,200 | 0 | 1,517 | 248,138 | 992,552 |

At four the Compass withheld all 3,200 false reports and kept all
28,800 clean reports (90% coverage). The budget grid skipped three.
Exhaustive enumeration showed at most two blind fresh primes and at
least six available on each original pair. Three distinct fresh tests
therefore suffice on these pairs in any order.

### Which path reaches truth?

The two switches vary independently. The readings of every ordinary
sensor are held fixed. The previous one-threshold challenge reproduced
its earlier result. Bracketing checks the exponent's lower and upper
boundary, omitting a lower boundary already known from the cap.

| Actuator input | Exponent reference | Directed, four allowed | One threshold | Bracket, two allowed |
| --- | --- | ---: | ---: | ---: |
| Substitute | Substitute | 0 | 0 | 0 |
| Truth | Substitute | 3,200 | 0 | 0 |
| Substitute | Truth | 0 | 2,689 | 3,200 |
| Truth | Truth | 3,200 | 2,689 | 3,200 |

Counts are detections out of 3,200. With a reliable exponent reference,
bracketing used 51,521 questions, 206,084 extra credits and zero actuator
actions. The initial selective plan here has exactly one measured prime.
The two-question cost for bracketing does not generalize to arbitrarily
large plans.

In the fully substituted control, the exact counterfactual is an honest
world whose truth is the reported twin. The public records and all paid
responses match. With zero false alarms, zero detection is unavoidable.
A rule flagging more records in this paired comparison would flag the
same honest counterparts. A high prior probability of honesty by itself
does not identify individual substitutions.

## Scope, counterexamples and calibration

The frozen [stress test](stress.py) starts with 56 choices of two
primes through 19 and cap one or two. Ten exceeded the 4,096-bit bound
on the generating powers, ten were repeats, and 36 remained (24 at cap
one and 12 at cap two). This separate geometric test conditions on the
candidate and enumerates all coefficients on primes through 53. It is
not an end-to-end reconstruction benchmark.

| Uniform mean across pairs | Original six | New 36 |
| --- | ---: | ---: |
| Directed, one uniform fresh prime | 91.85% | 95.77% |
| Random coefficient on the same prime | 7.42% | 7.12% |
| Separated somewhere on the panel | 6/6 | 36/36 |

These averages enumerate choices exactly. The earlier 92.78% was a
sampled frequency. For the frozen deliberate blind spot, generating
powers $2^{720}$ and $3^{454}$ defeat every prime through 19. All are
occupied in this example. Prime 23 works with coefficient 13.

The [exploratory follow-up](followup.py) was added after seeing the
frozen results.

- Prime 53 by itself separated all six originals and 30 of the 36 new
  pairs. It was occupied in the remaining six. All 42 pairs have at
  most two blind fresh primes on the chosen panel.
- To put pressure on the fresh-prime rule, we searched for a longer
  initial run of blind fresh primes beyond the generation size limit.
  From $B=3^{7632}$ and $C=2^{12096}$ form
  $(a,b,c)=(B-C,C-1,B-1)/\gcd(B-1,C-1)$ and $(a,Bb,Cc)$.
  Both agree at cap two. Primes 5, 13, 17, 19 and 37 are all unused
  and blind. Four of the nine unused primes separate them, including
  23. Five of 126 possible four-prime subsets miss this substitution.
- A one-step calibration slip changes $m$ to $m+1$ modulo $p$ on an
  honest preparation. All 102 clean directed probes raised false
  alarms under this forced error, compared with zero without it.
  A contradiction locates an inconsistency in the chain. Attributing
  it to the initial report requires trust in the intervention.

## Formal results

Lean 4.35.0 and FormalGen checked ten additional declarations alongside
the previous fifteen. The prior powers and twin constructors were
generalized while retaining the earlier theorem statements.

- `indistinguishable` and `noClosedDetector` apply to decision trees
  with arbitrary requests and binary responses. If all responses agree,
  so do transcript and outcome. Fixing the private random tape gives the
  same statement per realization.
- `gapTest`, `nonzeroGap`, `targetExists` and `occupiedBlind` prove
  the arithmetic facts used above. `somePrimeSeparates` gives a
  separating prime for every distinct pair. If both totals are bounded
  by a known H, `heightTest` implies a prime above $H^2$ suffices
  with the directed coefficient. Selecting and transmitting arbitrarily
  large integers can be costly.
- `fixedModulus` and `fixedPanel` prove that for every positive cap
  and every fixed finite list of primes there are two distinct equations
  with matching capped data and matching support answers for every
  coefficient at every listed prime. The construction takes two
  generating primes outside the list and ensures the larger power
  returns to one modulo the panel product. The first terms coincide and
  the second terms are congruent throughout the panel. Adaptation within
  that fixed list cannot help on this pair. This does not rule out new
  primes, other actions or additional information.

These are proofs for the stated observation model. The outcome counts
and cost assumptions are separate computational evidence.

## Reproduce offline

From this directory in the Lab managed disk-backed Scratch environment,
with Python 3.14, NumPy, SciPy, the Lab FormalGen installation and Lean
4.35.0, run the following.

```sh
python3 -B ../selective_resolution/verify.py --check
python3 -B experiment.py --check
python3 -B followup.py --check
python3 -B test_coherence.py -v
```

[probe.py](probe.py) chooses actions. [experiment.py](experiment.py)
restores 320 tape loans through the previous generator, verifies the
ordinary reports, checks the paired counterfactual and replays each
budget from a consumable dictionary containing only paid responses.
The source hashes use paths relative to this directory. Read the
`rows` tuples in the order given by `columns`. [Tests](test_coherence.py)
also check separately enumerated small sums and every three-prime
subset on the original and new panels.

carrier: catalytic_tape
geometry: ordered primitive sums and support bits after a shear
tape-native loop: borrow, disturb, read, restore, plan, challenge and replay
repro: python3 -B experiment.py --check
hardware dependency: none
