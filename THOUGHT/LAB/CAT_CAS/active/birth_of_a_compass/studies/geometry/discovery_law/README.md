# When can the Compass predict discovery?

**A learned measurement was exact on single cycles.** It watches two
ports as the same button is pressed repeatedly and asks whether their
agreement ever changes. On arbitrary single buttons it can miss alternative
interpretations. Lean proves both the success condition and the direction
of the error.

The general result is a separate theorem. Given fixed public probes, a
question about two hidden ports and uniform signed translations, the
chance that the probes will settle the question is **zero** when the
agreement constraints contradict. Otherwise it is **1 / 2^r**, where r is
the number of independent binary constraints.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2

## The sign the old Compass missed

In [menu 6](../../../records.jsonl#L7) the question is whether B and E agree.
Two probes differ in a single sign. Both produce the original feature
vector (1, 8, 4, 4). A minus below negates an agreement vote.

| Probe | All possible rewrites of BE | Rank | Chance of settling BE |
|---|---|---:|---:|
| 2 | BE, -BD, -CD, -CE | 2 | 0 |
| 3 | BE, -BD, +CD, -CE | 2 | 1/4 |

Multiply the four votes. Each port occurs twice and cancels. In probe 2
the product is -1. Four identical votes always multiply to +1, so
unanimity is impossible. In probe 3 the signs are consistent and two
independent conditions remain. Neither probe happened to settle this
particular draw. These are probabilities **before** purchase.

Across the original 1,536 one-button choices the learned table tied 314
times. In 52 ties some probability was lost. Averaging uniformly over
tied choices and all possible frames, a perfect selector adds 6.25 expected
certificates (503.5 to 509.75). This measures a gap on the existing menus.

## What the kernel proves

[Discovery.lean](Discovery.lean) uses finite signed permutations at any
dimension n. An observation relates a public operation a and a receiver
operation b by a m = m b, with m the actual translation.

1. `fiber` and `license` show that every other compatible translation has
   the form h m, where h commutes with every public operation. Conversely
   every such h gives a compatible translation. The answer is licensed
   exactly when all these alternatives agree with m.
2. `reduction` writes the signs of m x as bits z. If h sends i,j to p,q
   and flips exactly one endpoint when f=1, agreement is the binary equation
   `z_i XOR z_j XOR z_p XOR z_q = f`. Repeated indices cancel.
3. `law` counts the solutions. A row adds one to rank if it is nonzero
   on some vector in the kernel of previous rows. Translating by that
   vector pairs solutions with failures, so the new row halves the count.
   A dependent row is redundant if a solution exists. The inconsistent
   case has zero solutions. Counts are integers throughout.
4. For any fixed input x and each unsigned permutation, the complete set
   of sign choices makes m x uniform. A nonempty list of wirings with
   uniform signs suffices for the counting result. We use all wirings,
   with all compatible signed frames admissible. A restricted support,
   biased signs, a posterior from past purchases, or adaptive choice can
   change the prediction problem.

The proof accepts a complete list of the symmetries and a complete,
duplicate-free sign cube. It proves the counting and agreement statements
from those premises. The fast Python search and its identification with
the tape measurements are tested separately.

## How the fast predictor avoids enumerating frames

[Prediction code](predict.py) picks a destination for port i and propagates
the equation h a = a h through all public buttons. It needs only n positive
seeds because negating the entire map leaves a pair vote unchanged. A
conflicting sign or reused destination rejects the seed. If j lies outside
the component of i, reversing that component contradicts the vote.

Propagation is complete in this model. Positive powers of a finite
permutation include its inverse. Hence the reachable set is the whole
component. An injective consistent assignment covers the destination
component, since its image contains the seed and is closed under each
generator. An assignment onto the original component extends by identity.
An assignment onto a different component extends by swapping the components
with the inverse assignment on the other side. The resulting global map
commutes with every button. This justifies retaining every surviving image.

With k buttons, propagation examines at most k n^2 route entries. At most
n rows remain for binary elimination, apart from an immediate two-row
contradiction. The code returns a sufficient contradictory subset in that
case. Only the consistent branch uses rank for its probability.

[Direct replay](independent.py) groups actual receiver replies and checks
votes for each hidden frame. It uses no commuting maps or rank computation.

| Public worlds | Exact prediction comparisons | Differences |
|---|---:|---:|
| Four ports, all 384 singles and 73,536 unordered distinct pairs | 443,520 | 0 |
| Five ports, 72 sampled sets of one to three buttons | 720 | 0 |
| Six ports, 12 sampled sets of one to three buttons | 180 | 0 |

At four ports x is all positive. Larger comparisons draw x independently
and exhaust each frame population. Scale checks from 12 to 256 ports use
a cycle, a cycle with one twist, and a cycle plus a marker. At 12 ports
the answers were 1/1024, 0 and 1. At most 12 seeds covered a space of
1,961,990,553,600 frames. The 256-port case is a constructed algebraic
fixture, outside the byte-length limit of the tape audit. The learned
observer still enumerates initial signs in the second search.

## What the observers learned

The [first protocol](PROTOCOL.md) separates empirical feedback from the
[learner](observer.py). We provide a noiseless linear environment and
balanced sign preparations. The observer fits a shared orthogonal basis
to raw one-step transitions, then predicts the next embedding by least
squares. The basis retains every dimension. A direct linear transition
fit can express the same dynamics. No claim of an advantage from embedding
or of neural JEPA training follows.

Two runs with independent random streams trained on matched pairs of
four- and six-port cycles. Their 51 and 54 distinct buttons overlap by
14. Both chose the same rule from the same search space and tie order.
Find the earliest strongest return at the first queried port and prefer
the button that returns the original sign. This separates the two probes
in menu 6 as well. Four-port trials can overlap training.

- On 160 new matched choices at 8, 10, 12, 14 and 16 ports both earned
  160, compared with 82.5 for a one-press restriction with half credit
  on ties. A single shuffled feedback control chose the opposite sign and
  earned zero. One shuffle provides too little data to estimate a null rate.
- We offered constant, affine and geometric extrapolations of two measured
  reward levels. Their exact matches were 160, 160 and 320 of 320. The
  geometric family was supplied. Two calibration sizes do not identify it.
- Changing only the question to ports two steps apart cut the geometric
  score to 160/320. It called 64 possible outcomes impossible. Winning
  choices obscured this failure because 64 pairs now had equal true value.
  On the full four-port family the first forecast matched 1,224/2,304.
  Always predicting zero would match 1,536.

### The second search

After seeing that failure we supplied [a new search](FOLLOWUP.md) over
all 16 Boolean readings of two predicted signs. The observer scores how
often each reading remains constant across repeated presses, averaging
uniformly over possible initial signs. Training still uses the original
adjacent-pair feedback only. Both runs selected exactly tables **6 and 9**,
disagreement and agreement. Complementing a reading preserves constancy.

| Probability forecasts | First geometric readout | Learned pair reading |
|---|---:|---:|
| Adjacent questions on held-out even cycles | 320/320 | 320/320 |
| Two steps apart on those same cycles | 160/320 | 320/320 |
| Fresh odd cycles, 5 through 15 ports | untested | 96/96 |
| All four-port buttons and pairs of ports | 1,224/2,304 | 1,704/2,304 |

The odd cycles are the fresh test after redesign. The even retest and
the broad four-port diagnostic use previously examined families. The
programs operate through the original [tape interface](panels.py).
All 320 proposed words matched held-out readings. A further 2,016 history
positions on fresh odd cycles matched the proposed Boolean readout.
The runs disturbed and restored the tape 440,320 and 523,776 times respectively.
Separate SHA-256 receipts and costs are in [results.json](results.json).
The two runs repeat calibration. This is a different measurement budget
from the [original selector](../../../README.md).

## How the instrument can recognize a limit

On a single button every power is a symmetry. A vote changing under
one power rules out unanimity. A stable vote can still change under an
unseen symmetry. For instance, repeatedly pressing the identity preserves
every vote, yet observing the identity tells us nothing about the frame.

- `upper_bound` proves that stability across powers can only overestimate
  the true probability. All 600 errors went in this direction.
- `cycle_exact` proves equality if the sampled powers reach every port
  from the first queried port. Each commuting map then agrees with a
  power at that port up to sign. Commutation carries the same sign to the
  second port. The sign cancels in the relation.
- `split_zero` proves an invariant coloring separating the endpoints
  supplies a vote-reversing symmetry. Different cycles give such a coloring.

The [reporting rule](guard.py) is a post-hoc application of these proofs.
It trusts zero bounds (960), keeps positive estimates with full coverage
(288), and corrects separated endpoints to zero (576). It reports
**1,824/2,304 probabilities with zero errors** and abstains on 480.
These counts rely on exact learned dynamics in the calibrated world.
The rule was added by the researcher. It is distinct from the raw scores.

Neither search learned general binary rank. Reusing a measured operation
also cannot remove the original ambiguity between m and -m. The observer
had a supplied vocabulary, feedback and two researcher-defined objectives.
These results concern a finite model of experiment selection. They leave
Q31, general Q34, the Living Formula and metaphysical claims open.

## Reproduce

Use Python 3.11+ with NumPy, SciPy for FormalGen, Lean 4.35.0 and the
Lab's managed disk scratch. Run here. The verifier replays both experiments,
checks all seven named theorem dependencies, compares the two linked evidence
files byte for byte, and requires a kernel-checked FormalGen chain.

```sh
python3 -B -m unittest -v test_discovery
python3 -B run.py --check
lean Discovery.lean
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

Only `run.py --write` and `verify.py --write` regenerate their respective
artifacts. The FormalGen chain links the menu 6 rank and consistency
witnesses to the forecast. The numerical checks bind the general proof
and the replayed evidence. Lean checks the mathematics. FormalGen checks
the transfer, declarations and custody. Neither verifies floating-point
learning or Python code as a theorem.

## Next step

Two disjoint swaps (B C)(D E) leave BE unresolved and give BC a 1/2
chance. The first pair is separated, while the second can move to DE
under a symmetry exchanging the cycles. Test whether the observer can
learn to compare disconnected cycles from histories without being given
the exchange map. Keep the 480 abstentions as the diagnostic and draw
new disconnected worlds for evaluation.

carrier: catalytic_tape
geometry: signed cycles, agreement under powers and exchange of components
tape-native loop: borrow, disturb, compare histories, invert, verify
repro: python3 -B run.py --check
hardware dependency: none
