# Which part of trust has to survive a handoff?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability

**The current mean tells the reader how much to trust a message today.
Its second moment tells us something about how that trust will move
tomorrow.** Repeating this argument exposes the other moments. The
[scored comparison](README.md) tested learning. This retrospective
study tests whether a new reader could continue it.

## Two histories that look identical

Start with uniform weights on 21 link strengths a = i/20. The evidence R
is the mean likelihood within the announced class divided by the mean
likelihood over all words. Multiply the weights by 1 + (R − 1)a,
normalize, then redistribute 1/32 uniformly. Forecast with the prior
mean before incorporating the next event. With exact arithmetic we get

| Earlier ratios | Mean now | Second moment | Mean after the same R = 3 |
| --- | ---: | ---: | ---: |
| 1, 1 | 1/2 | 41/120 | 2261/3840 |
| 3, 33/95 | 1/2 | 16531499/49344000 | 919564469/1579008000 |

Any update rule whose only state is today's mean must issue the same
successor in these two cases. The registered rule gives two different
answers. [Trust.lean](Trust.lean) checks this with integer weights. These
ratios are algebraic inputs. We make no claim that this exact pair of
histories occurred on a clock.

## Transfer on recorded evidence

[The specimen](trust.holo) is a CAT_CAS_HOLO_GEOMETRY 1.4.0 hybrid
software object. It carries 21 binary64 masses, their basis, the neutral
reference, update, constraints and projection boundary. These coordinates
cost 168 bytes. The specimen is 2,809 bytes with the envelope. It comes
from the first recipient after the first 32 events of its first
stream. It contains no correct shape, future evidence, routing label or
private orientation. The step count is for the receipt. The update takes
only the weights and R.

[The reader](memory_trust.py) measures the coordinate bytes through a
borrowed XOR tape. It checks the loan and meter have been restored. This
restores the software workspace. The learned weights are retained
explicitly. The history binds the initial and final distributions of a
block. It omits the individual observations. An independent pin verifies
the entire expected byte string. The shared validator checks the internal
digests and the local decoder requires an exact schema, simplex and
restoration receipt. An attacker who can replace all trusted pins is
outside the test.

A second reader resumes from the serialized state and receives the same
subsequent likelihood ratios as the uninterrupted reader. The control
gets exactly the same first mean, then reconstructs the distribution
of minimum variance supported on the two adjacent grid points. The
recipients see no new readings.

| Checkpoint after event | Continuations | Priors checked | Later priors differing in control | Mean absolute difference | Full minus control, bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32, 64 | 1,984 | 63,488 | 61,504 / 61,504 | 0.06211 | +0.03651 |
| 16, 48, 80 | 2,976 | 47,616 | 44,640 / 44,640 | 0.07231 | +0.01954 |

Full-state continuation matched the uninterrupted implementation
coordinate for coordinate, including every terminal state. All 111,104
prior means matched the independent replay within 10⁻¹². The control
columns exclude the deliberately matched first mean. Differences count
absolute errors above 10⁻¹². Bits measure average predictive log score
per later recipient block. Some windows overlap. These checks reuse
the same evidence and provide no independent estimate of gain.
See [handoff.json](handoff.json).

This test establishes that this particular state is sufficient and the
mean alone is insufficient. It says nothing about an advantage of the
file format over another lossless encoding. A second carrier has yet to
be tested. No EIGEN_BUDDY model participated.

## Why the twentieth projection can matter

Let mₖ(t) be the k-th moment of a before event t, r(t) = m₁(t), and
uₖ the uniform moment. Set b(t) = R(t) − 1. The update gives

```text
32 mₖ(t+1) = 31 [mₖ(t) + b(t) mₖ₊₁(t)] / [1 + b(t) r(t)] + uₖ
```

If b(t) is nonzero, solve this for mₖ₊₁(t). Given 20 consecutive
**exact** means and the 19 intervening positive ratios, each different
from one, adjacent means give 19 second moments. Repeat with the shorter
column until the initial twentieth moment is known. Mass one supplies
m₀. For each grid point take the degree-20 polynomial that is one there
and zero at all other grid points. Its expectation is that point's
weight. This recovers the entire initial state. [The rational
decoder](continuation.py) does eight exact round trips using two
different evidence sequences and four initial states, including the
normalized exact binary fractions of the saved specimen.

The depth is sharp over arbitrary distributions on this grid. Start with
the binomial coefficients of order 20 on even indices in one case and
odd indices in the other. Normalize each by 2¹⁹. Mix each with 1/32
uniform mass. The two states have total variation distance 31/32.
Their alternating difference annihilates polynomials of degree below 20
by the twentieth finite difference identity. Their first 19 forecasts
therefore coincide under any common sequence of ratios. With R = 3
at each step, the twentieth prior differs by **1.16842 × 10⁻¹⁵**.
All 20 agree at 12 decimal places. Neutral R = 1 never exposes this
difference. [The certificate](Continuation.lean) checks the masses,
moment contrast and exact 20-term comparison. The small separation
shows why rounding can make the reconstruction unreliable.

One might worry that the uniform start confines the algebraic learner
to a much smaller family. Here is a local check. Use unnormalized
column weights w, initially all ones, X = diag(0,…,20), and
S = 651 I + **1** **1**ᵀ. One step multiplies by
S(20 I + (R − 1)X). Propagate the current state and all earlier derivative
columns through that matrix. Append SXw for this step's derivative.
At twenty ratios all equal to three, the state and twenty derivatives
form an invertible 21 by 21 matrix. The integer determinant reduces
to 361887 modulo 1000003. Lean checks an explicit inverse modulo that
number, generated independently of the direct determinant calculation.
Normalization removes the common scale direction, leaving twenty
independent local changes. Hence for freely variable positive ratios
the normalized image contains a relatively open set of the simplex.
Small perturbations there along the alternating binomial direction
also defeat a 19-prior test. The displayed parity pair itself need
not be reachable from uniform.

The depth refers to this particular scalar query, with exact arithmetic
and no side information. It imposes no lower bound of 21 stored floats.
Discrete physical sensors restrict the possible evidence histories.
Approximate compression can still be useful at a stated tolerance.

## What the certificates cover

- [Ranks.lean](Ranks.lean) checks finite arithmetic on three matrices.
  [The generator](rank_proof.py) constructs each Gram entry by summing
  (1 + x·gy)ʰ over the 44 signed cycle symmetries. This is 44 times the
  inner product of the orbit averages of the h-fold tensors of (1,x).
  Rank therefore measures the span of class moments through degree h.
  Indices are permuted with pivots first. The lower witnesses are scaled
  left inverses of blocks of sizes 5, 31 and 71. Upper witnesses have
  independent trailing coordinates, zero sums and jointly touch every
  class at orders two and four. The checks also distinguish the pure
  rows and evaluate the registered mixture contrasts.
- To check many columns at once the certificate packs them in base 2¹²⁸.
  Signed coefficients x are stored as x + 2⁸⁰ with the same offset
  added on the other side of each product. After subtraction each digit
  has magnitude below 71 × 2⁸⁰ × 2²⁴ + 2⁹⁶, less than the base. A zero
  packed difference forces a zero units digit and a zero quotient by
  `peel`. Repeating this argument gives all the column equalities.
  [moments.py](moments.py) also checks modular ranks and enumerates
  monomials independently. The thresholds apply to this alphabet.
  [TRUST-01](../../../../_refactor/OBSERVABILITY.md) finds a different
  final threshold for a sparse alphabet.
- [Trust.lean](Trust.lean) checks the squared-loss identity, the two
  histories, totals, signs, budget and comparison counts.
  [Continuation.lean](Continuation.lean) checks the later distinction
  and the modular inverse. Direct Lean and FormalGen checked 24 theorems
  in total. [Proof receipts](proofs.json) and the [continuation
  receipt](certified.json) list dependencies. The source-to-data
  bindings, Python simulation, population interpretation, general
  reconstruction argument and statistics remain outside those Lean
  theorems.

## Next step

Give a candidate representation the permitted input state once. Then
supply future evidence one event at a time after it emits each prior.
Keep the original hidden from the decoder. Count every retained byte,
conditioning variable and lookup table. Check restoration and reject
hidden labels, uncharged replay, and a substituted state with the
same first mean. Use exact examples for symbolic representations.
For approximate ones fix forecast tolerances, log loss and resource
limits before exposing fresh streams.

Passing that test shows preservation. To claim discovery, require the
candidate to propose a legal measurement that separates a previously
indistinguishable pair. Compare against the original instrument and
a matched sham at equal cost. Verify restoration independently and
require improved held-out decisions. Treat the allocation question
in [the main report](README.md) as a separate test.

carrier: catalytic_tape
geometry: rotation classes of balanced patterns and the laws of repeated observations
tape-native loop: borrow, apply XOR phase changes, read, reverse, verify, update
repro: python3 -B run_study.py check
hardware dependency: none
