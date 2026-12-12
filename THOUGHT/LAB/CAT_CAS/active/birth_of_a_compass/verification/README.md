# Lean and FormalGen verification of the Compass

**Case 47 has a proof for all compatible maps.** One probe cannot tell
whether B and E agree, even with a different response. Probes 1 and 4
together force the answer "different" for the recorded responses. A second
Lean file computes the learned and random scores on the fixed panels with
integer arithmetic. FormalGen checks the files and links them to the data.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: separate universal proofs from finite replay and custody
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four signed coordinates and a supplied measurement interface

## A proof that does not need the sample frequencies

[Compass.lean](Compass.lean) uses signed wires. Each of four output slots
reads a different input and may negate it. A measurement of source operation
a gives receiver operation b. A compatible translation m satisfies
`a m = m b`. The kernel checks these claims directly.

- `single_balance` constructs an involution preserving each possible reply
  while reversing the B/E answer. For buttons 1, 2 and 3 it flips E. For
  button 4 it flips D and E together. Under the uniform prior each nonempty
  response class splits exactly in half. An asymmetric prior need not.
- `pair_exhaustive` reconstructs all four wires from the E wire using the
  equations for 1 and 4. The first equation says E must read C up to sign.
  The rest of the map then follows. `survivors` proves that both resulting
  maps are valid and fit **all four** replies. `joint_answer` proves that
  both imply B differs from E. `other_pairs` supplies an opposing witness
  for each other pair using maps 48, 50 and 324.
- `global_obstruction` works for any collection of these observations.
  Negating every output of a compatible map preserves the observations and
  every hidden pair product, but reverses every sign relative to A.
- `reverse_answer` and `undo_left` give the more general argument for a
  commuting signed permutation that reverses a question. The operation
  preserves the response class and has a left inverse given the inverse
  permutation. This explains the symmetry test in the finite replay.

## Exact finite computation

[Sweep.lean](Sweep.lean) uses a 384-bit natural number as a set, one bit for
each signed permutation. It builds a reference encoding from the 24 orders
and 16 sign patterns. `columns_checked` checks every bit of the cached
lookup table. The kernel reduces the replay using `decide +kernel`.
Inputs are integer literals, with four three-bit wires per route. Low bits
index the port, the third bit indicates negation. No Python answer labels
enter the Lean scoring code.

| Checked result | Exact values |
|---|---|
| Training | All 37 question-aware profiles from 256 source panels |
| One purchase | Learned 29,960 / 92,160. Uniform 718 / 6,144 |
| Two purchases | Learned 91,440 / 92,160. Uniform 7,411 / 9,216 |
| All singles balanced | 190 questions, 181 with a conclusive pair |
| Two purchases on those 190 | Learned 10,800 / 11,400. Uniform 591 / 1,140 |
| Signed coordinate and button changes | All 3,072 transported tie sets reproduced |
| Restricted access, two plus two | 930 / 1,024. Uniform 930 / 3,072 |
| Restricted access, one plus three | 761 / 1,024. Uniform 1,508 / 3,072 |

Each training observation contributes one trial and possibly one success
to a 16-bit counter. No counter can exceed the 15,360 trials. The tables in
`Sweep.lean` and the expected packed counts are tied to the same saved rows by
[fixture.py](fixture.py). To calculate the feature sizes, divide the order of
the common symmetry group by the order of the subgroup fixing the pair,
first ignoring sign and then preserving it. Compare smoothed success ratios
by cross multiplication. A question contributes only if the family is
nonempty and the sets of maximizing choices agree with both logged choices.

A tied choice splits 60 credits evenly among up to six arms. The nine
reported totals occupy base-100,000 digits with a maximum of 92,160 per
digit. The kernel checks the integer totals and the three strict comparisons
with uniform choice. The 180/190 result is expected credit over ties.
The independent Python verifier checks exact balance for every possible
reply by counting signs, without using the reversing-symmetry shortcut.

For transfer, Python recreates the two coordinate changes and button order
from seed 31004, transports the original choices and measures the renamed
panels. Lean recomputes the best choices from each new panel and checks the
same summary. This tests the sampled changes. For restricted access, Lean
uses the published five-row training table, the hidden frame to construct
replies, and the public link counts to choose another port. It checks the
one-port scores and the totals after buying all three allowed readings.

## FormalGen and the trust boundary

[verify.py](verify.py) requires a live Lean 4.35.0 kernel. It checks source
hashes and the encoding of all panels, regenerates the formal proofs' lock
hashes, inspects printed dependencies and verifies two chained evidence
receipts. The dependency allowlist is the standard Lean principles
`propext` and `Quot.sound`. There are no admitted statements, user-defined
axioms or native evaluation shortcuts. The handler rejects static-only status.

The FormalGen edge goes from [restrict](compass_restrict.mechanism.json)
to [certify](compass_certify.mechanism.json). Its three typed shared values
are frame IDs 49 and 62 and state 3. The point passed exact rational
feasibility. The automatically generated domain and composition theorems
are conditional on the declared laws. The independent handwritten Lean
proofs provide the mathematical argument. The [first receipt](evidence_restrict.json)
binds the case and signed-wire proof. The [second](evidence_certify.json)
also binds the finite proof, chain, independent replay and data hashes.
A receipt alone does not certify the scientific content of a claim.

The trust boundary includes the fixed experiment, Python translation of data
into literals, and the identification of the Lean model with the simulator.
The kernel does not prove the Python program correct, the randomness of
the draws, the floating-point baselines, bootstrap intervals, tape hardware,
or universal generalization. The follow-up's training table is an input.
The main question-aware training counts are recomputed. The recoding and
initial probe design are supplied. No ontological conclusion follows.

## Reproduce

Run from this directory using the Lab environment, Python with NumPy and
SciPy, and the pinned Lean toolchain. FormalGen discovers the installed
toolchain automatically. Its temporary compiler inputs use the launcher's
managed disk scratch. Allow a minute or two for kernel reduction.

```sh
python3 -B verify.py
python3 -B -m unittest -v test_verification
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

To check only the mathematical files with the pinned Lean on your path,
run `lean Compass.lean` and `lean Sweep.lean`. The default verifier compares
both sealed files byte for byte. Only `verify.py --write` regenerates them.
[Negative controls](test_verification.py) reject changes to the conclusion,
reply, selected probes, source counts, proof method, domain and evidence.
The [original experiment](../README.md) has separate simulator replay commands.

## Next step

carrier: catalytic_tape
geometry: signed translations on four hidden ports
tape-native loop: prove the sensor inversion law and connect it to each calibrated route
repro: python3 -B verify.py
hardware dependency: none
