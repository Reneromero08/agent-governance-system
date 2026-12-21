# The same clock can support two habits with different response times

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B histories.py --verify && python3 -B histories_check.py && python3 -B histories_view.py
Research-Gate: diagnostic theory, all three rounds complete, stopped

[Contract](HISTORIES.md) · [Interactive clock](histories.html) · [Ledger](histories.json) · [Code](histories.py) · [Cross-check](histories_check.py) · [Lab history](GOAL.md)

**Result.** Knowing how a system would respond to every allowed future
test defines predictive identity. That definition still depends on which
tests are possible. In these clocks the same motion supports two ways
of transferring records. Both reveal every position over time. They
disagree on how soon changing one symbol becomes visible in the
distribution of the other. Consistency alone did not select a physical
observer or a geometry of influence.

**A more precise result emerged.** In the balanced family below, a
three-symbol history identifies the entire clock position exactly when
the first reverse response averages to zero. A hidden influence and a
particularly informative record can coexist. This statement is about
the specific averaging procedure. Individual positions can react immediately.

## What Peirce changes about the question

Raúl's Pierce collection raises two ideas. The discussion of Peirce's
sign, object and interpretant in *The Unified Architecture of Space,
Logic, and Inquiry* and the chat on semiotics suggests following what
a distinction does next. Section 5 of *Mathematical Semiotics and
Quantum-Field Models of Meaning* suggests checking whether interpretations
fit together across contexts. Both are prompts for the experiment.
No field theory of meaning or empirical claims in those files are assumed.

Peirce relates a habit to how it would guide action even in unlikely
circumstances in [How to Make Our Ideas Clear](https://www.peirce.org/writings/p119.html).
The [account of the interpretant](https://plato.stanford.edu/entries/peirce-semiotics/)
motivates separating a sign from its effect. Here we use a deliberately
narrow physical analogy. A clock distinction is the object of a reading,
A is a sign and the later B is its effect. The rule must work across
every admissible branch. This is our model, not an identification of
quantum measurement with Peirce's theory of meaning.

The nearest mathematical precedent is [Barnett and Crutchfield on
input-output processes](https://arxiv.org/abs/1412.2690). Equivalent
predictive states can be defined once the available inputs and outputs
are specified. That leaves the origin of those operations open.
Compatibility of descriptions and uniqueness of a description are
separate requirements. We do not assume a network of contexts or
predetermined answers to incompatible quantum measurements.

## 1 · Which differences survive every possible continuation?

Start with a pure launch projector P and one global reversible step U.
No coordinates for observers are supplied. Compare three choices.

* If there are no outputs, every history has the same empty prediction.
* If the launch can be tested, allow waiting one tick, returning yes
  (P) or returning no (Q = I − P). Both outcomes use projection as the
  state update. Testing is an external capability. U and P specify the
  matrices without demonstrating that an apparatus exists.
* If arbitrary global measurements are possible, every distinct density
  matrix is distinguishable in principle. A projector onto a positive
  eigenspace of the difference suffices.

For two nonzero-probability pasts use their normalized current states
rho and sigma. They are predictively equivalent if every future outcome
word has equal probability. Starting with I, take the smallest real
linear space of self-adjoint effects closed under

    E -> U* E U          E -> P E P          E -> Q E Q.

An outcome word has probability tr(rho E) for its backward effect.
Induction generates every such word. Conversely every vector in the
closure is a linear combination of word effects. Equality on the span
therefore suffices for all lengths. Adaptive trees use the same leaf
effects with sums over branches. Equality on all finite prefixes also
fixes the probability law of infinite output sequences for a specified
protocol. There is no simultaneous assignment to hypothetical
incompatible tests. Interventions outside the alphabet are separate
experiments. In particular the symbol exchanges below are extra controls.

For an alphabet fixed this way the largest probability gap over allowed
tests defines a pseudometric. Its zero classes give predictive states.
This quotient labels response patterns. It can merge two different
physical realizations with the same behavior or split two memory states
of one device. It does not by itself identify the device.

| Field and global size | Generic, wait then test | Generic, arbitrary repetitions | Clock, either protocol | Invisible clock directions |
|---|---:|---:|---:|---:|
| Real 8 | 34 | 36 | 8 | 28 |
| Complex 8 | 58 | 64 | 8 | 56 |
| Complex 27 | 704 | 729 | 27 | 702 |

Ranks include the identity direction. A trace-one state has one fewer
free coordinate. Two rotated presentations agreed for each of six
systems. Generic rows are numerical findings on three draws. In these
examples even a single kind of repeatedly available probe exposes the
whole state in the sense of distinguishing distributions over repeated
preparations. It does not reconstruct an unknown state in one run.

For a clock, v_s = U^s v_0 gives D orthogonal rays by the root-of-unity
sum. Waiting and testing can pick out any one slot. The maps preserve
diagonal effects in this recovered basis, so the span is exactly the
D diagonal directions. The two opposite signs of (v_0 ± v_1)/sqrt(2)
give orthogonal states with identical predictions for every such test.
Conversely any two different slots have distance **one**. Their return
times differ and one test separates them perfectly. Thus this geometry
distinguishes positions without establishing which are neighbors.
Time order comes from the supplied motion.

## 2 · Two rules that always transfer a sign

The controlled clocks offer a decisive counterexample to uniqueness.
Only after discovering the orthogonal orbit, assign a cyclic word B to
the D = q³ slots. A(s) = B(s+1) labels the same system a tick ahead.
Each symbol projector is the sum over slots carrying that symbol.
Consequently U* P_B(j) U = P_A(j) exactly for every symbol. This works
for arbitrary input states. The optional return probes commute with
these current readings and preserve definite symbols on possible branches.
After any history the same transfer rule applies to the next wait.

We imposed the rule by construction to see whether even a perfect
transfer singles out its participants. It is a possible autonomous
relay, not a demonstration that a reader, intention or enduring memory
formed spontaneously. No intervention is needed for the forward step.

| Symbols | Reading | B in cyclic order | Positions resolved | Shortest sufficient prefix |
|---|---|---|---:|---:|
| 2 | I | `00010111` | 8/8 | 3 |
| 2 | II | `00100111` | 8/8 | 5 |
| 3 | I | `000100201101202102211121222` | 27/27 | 3 |
| 3 | II | `010000201101202102211121222` | 27/27 | 4 |

Each ordered pair (A,B) occurs q times. Hence both readings are
balanced and statistically independent at a uniformly chosen tick.
Each A stream is a rotation of its B stream. Both individually
distinguish all slots given sufficient history. A constant reading
gives only one class. The binary result holds over both fields.
The first word contains every triple once. The frozen search found the
second at the sixth binary or third ternary candidate by reversing an
interval with equal endpoints. The words have different numbers of
distinct triples, so shifting the time origin or renaming symbols
cannot equate them.

Both are defined over the **entire** orbit. They agree on the original
U, P and all primitive probe statistics. Their additional symbol streams
differ. Given a specified receiver and its complete labeled outputs one
could distinguish them. The undivided input supplied no such receiver.
This is different from [the earlier finite calibration](JOINT_RESULT.md),
where even the physical intervention was held fixed.

## 3 · How early can an observer detect the return?

Condition on A = x and B = y, uniformly over the q remaining slots.
Index these slots in increasing order by z. Exchange y with another
symbol at fixed A and z, a permutation on the whole space. Evolve
for t ticks. Compare distributions of A with and without that exchange.
The reported gap is the largest total variation over x and the symbol
pair. It ranges from zero to one. Reverse the roles to test the forward
direction. These are conditional interventions. Different readings
define different exchanges. The residual ordering does not affect the
uniformly averaged response.

| Conditional model | Reading | A to B at one tick | B to A at one tick | First positive average B to A |
|---|---|---:|---:|---:|
| Rebit or qubit | I | 1 | 0 | 2 ticks |
| Rebit or qubit | II | 1 | 1 | 1 tick |
| Qutrit | I | 1 | 0 | 2 ticks |
| Qutrit | II | 1 | 2/3 | 1 tick |

In the binary case hold A at zero. Reading I compares slots (0,1) to
(3,7). Next A contains one zero and one one on either side. Reading II
compares (0,3) to (2,7). Next A is always one on the first side and
always zero on the second. The motion has never changed.

**Why a zero gap is informative.** A three-symbol window of B is
exactly (B now, A now, A next). Every adjacent pair occurs q times.
Given current A, next A is therefore uniform. If varying current B
has zero effect on that conditional distribution for every A, the
distribution in each (A,B) cell must also be uniform. The cell has q
slots, so each next symbol occurs exactly once. This covers every
triple exactly once. The argument reverses. Thus, for any balanced
pair word of this length,

    zero first-tick average reverse gap
       iff every length-three word occurs once
       iff three successive symbols uniquely locate the slot.

This also explains why both allowed readings can have different
delays. Shortest possible identification time would be an additional
selection rule. It would settle the first-tick average in this family.
It does not by itself establish an owner or a spatial metric.

**Individual changes are immediate.** Holding z fixed instead of
averaging it out gives changed next values in both readings at tick
one. With the specified ordering the binary count is 4 of 4 comparisons
in each reading, and the ternary counts are 12 and 13 of 27.
These counts depend on the chosen correspondence between residual
slots. The two-tick result is a delay in visible statistics, never a
claim that microscopic influence has to wait two ticks.

**Entanglement control.** After selecting a reading the bijection
(slot) ↔ (A,B,z) permits a conditional tensor description. Prepare an
equal superposition of (j,j,0) and compare its fully dephased separable
mixture. Both individual symbol states are I/q. Waits and exchanges
permute slots. Return branches project onto subsets. Every finite word
therefore preserves equality of the two diagonal distributions, including
branch weights. The same holds for diagonal symbol tests. These tests
cannot establish a need for entanglement. A global projection onto the
coherent preparation accepts with probabilities 1 and 1/q respectively.
That control lies outside the return alphabet. The intervention table
uses uniform conditional preparations and is itself classical in slot
coordinates.

## Verification, costs and limits

Frozen at `0b910290a`. The prior program remains closed. The main
calculation groups equal phase ratios for the exact span of waiting
powers by the Vandermonde identity, adds the identity, closes under
the three maps and checks invariance. Numerical tolerance 1e−8.
The checker shares the input generator and ledger. It builds explicit
finite words by matrix powers, verifies the rank lower bounds directly
and independently recounts all delays and witnesses using integer counts
and rational probabilities. The full ranks are upper bounds by dimension.
For a generic simple spectrum the single-test span has at most one
direction per distinct phase ratio plus identity. Clock completeness
follows separately from the orthogonal orbit proof. Rotations test basis
independence and do not count as new draws.

The input requires dense knowledge of U and P. At D = 27 each complex128
matrix occupies 11,664 bytes. A full real effect basis uses 729² doubles
or 4,251,528 bytes before work arrays. Dense rank calculations on that
scale cost order D⁶ operations. The main ledger run took 2.21 seconds
and peaked at 152,112 KiB resident here. This excludes the cross-check
and viewer. The orbit search checked 8 or 27 delays in both directions
for each reading. No enumeration of infinitely many experiments or
free physical tomography is assumed. The clock directly predicts
all these readings by cyclic indexing. No computational speedup is claimed.

Ledger SHA-256 `b645a07a4d6f375acbab7e3462fd98de811b089294aa8af5e23e37cc0e0b4bfc`.

**Stop at 3/3.** The admissible instruments, symbol criterion and
averaging convention remain physical assumptions. No emergent split,
spatial dimension, light cone or universal impossibility established.
No fourth round. OFF-FRAME for a complexity crossing.
