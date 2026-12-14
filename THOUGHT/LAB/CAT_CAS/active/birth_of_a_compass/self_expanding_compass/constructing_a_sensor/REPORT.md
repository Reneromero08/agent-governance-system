# Building a measurement from repeat variation

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, let the reader construct a stable measurement from imperfect access and its own counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear measurement families, synthetic development and classical simulator transfer

The previous reader needed two specified error patterns and a
hypothesis about short changes. This time, on 23 new circuit
settings, the reader took a pair of anonymous records with
identical detectors. From a restricted set of extra taps it
constructed a measurement of whether their logical effects
differed. All 2,944 comparisons matched the reserved answers.
A direct linear baseline tied it and used fewer taps there.

I supplied the raw port, the clean preparation, the language
of binary subspaces, the development game, the curriculum of
disabled taps and the rule for withholding a single answer.
The learner chose the two programs using counterexamples,
wrote them to inherited weights and derived each measurement.
Access to raw records is a material addition. Detector outputs
alone did not recover the bit in any of these circuits.

## What changed in the weights

The [protocol](PROTOCOL.md) is at 877f2b20. The [learner](seek.py)
built 48 small unlabeled problems. It could propose 96 expressions
using up to five nodes. It had to give measurements that it could
actually build, that were stable across clean repeats and that
missed no available distinction between records with identical
detector outputs. The judge checked the finite possibilities
directly. It never supplied a logical target.

The old detector-only proposal missed available information in
39 of 48 cases. Seven programs survived. The shortest, `N~`,
keeps the parities unchanged by all repeat variations N. The
challenge generator then dropped ports in 480 ways. On 447 of
these the program demanded at least one unavailable measurement.

Two expressions survived the combined 528 systems. The shorter,
`AN~&`, intersects that earlier family with the span A of
available taps. The other, `A~N+~`, describes the same subspace
by taking the orthogonal complement of a sum. The first search
made 471 candidate checks, the second 1,441. The [packet](programs.holo)
contains the surviving programs and elimination witnesses.

For a concrete example, take four raw bits labelled 0 through 3.
In one generated problem the repeat variation flips bits 0 and
3 together. The available taps report bit 3, the parity of 0
and 2, and the parity of 0 and 3. The first two readings change
across clean repeats. The third is already a detector. Adding
all three modulo two cancels 0 and 3 and leaves bit 2. The
reader chose this combination on disabled example 55.

Each expression was encoded as executable opcodes in eight
base-four digits. The [native updates](memory.py) changed 2,096
existing parameters each and added none. They used 2,144 gradient
rows per edit and preserved all 1,072 joint numerical targets
within 3e-12. The later weights decoded both instructions,
the previous observation and its period of two. Decoding still
needs the ancestor, prompts, interpreter and output convention.
Both prior weight states are recoverable by digest. Replaying
the earlier development tasks checked retention.

## What the sensor measured

[Training and the public instrument](meter.py) were committed at
fb536389. Each of 24 ideal circuit settings received a separate
calibration. Removing all logical declarations preceded sampling
and detector conversion. A clean batch provided the span N of
differences from its first record. Single-bit perturbations and
a zero record measured detector rows D. The public input was
permuted. No logical value, task name, distance or error pattern
entered construction. The [sealed packet](sensors.holo) at
27de7cfc carries the variation and detector spaces, the new
measurements modulo D, and recipes or refusals for every port.
Logical scoring began afterward.

The proposal tests whether the space of stable measurements
has just one extra dimension beyond the existing detectors,
and whether the taps can realize it. If so, any representative
differs from the unique nontrivial logical measurement by
detector terms and possibly a constant. Both disappear when
comparing records with equal detectors. On arbitrary records
a representative can disagree with a named logical bit.

Only the [auditor](score.py) added back logical observables.
The [Stim tableau count](https://github.com/quantumlib/Stim/blob/main/doc/python_api_reference_vDev.md#stim.Circuit.count_determined_measurements)
independently confirmed the full dimension of predictable
measurements on all 24 settings. Each variation was invisible
to both detectors and logical outputs. In all 23 single-memory
cases the true logical row added one dimension. In every release
the learned row plus the logical row lay in the detector span.
This checks all pairs with matching detectors in the binary model.
It does not require counting the replayed pairs as independent
evidence for the algebra.

## Results and controls

For each setting the auditor sampled 128 fresh pairs with
controlled readout faults. It chose a random detector-preserving
difference without consulting any logical answer. Half the
pairs started with zero detector readings. The same pairs were
used for all port comparisons. The reader received the requested
tap values for each parity. It never received the fault pattern.

| Available readings | First program complete decisions out of 24 | Second program complete decisions out of 24 | Single-bit comparisons correct | Total selected taps | Direct linear taps |
| --- | ---: | ---: | ---: | ---: | ---: |
| All raw bits | 24 | 24 | 2,944 | 160 | 171 |
| All mixed bits | 24 | 24 | 2,944 | 511 | 485 |
| Half of mixed bits | 0 | 24 | 2,944 | 565 | 485 |
| Detectors only | 0 | 24 | Withheld | — | — |

A complete decision includes a correct report of missing
access or multiple remaining dimensions. The paired circuit had
two independent dimensions and three nonzero binary functions
of them. The reader preserved both directions on each enhanced
port. It withheld a single answer. All 24 detector-only
ports were diagnosed as missing access. No circuit was removed.

On the 23 single-memory partial ports, always predicting equal
got 1,479 of 2,944. A random parity using the same number of taps
per setting got 1,536. An individually useful tap existed in
three settings. The [post-score fallback](filter_basis.py) that
dropped unbuildable basis vectors without recombining them also
recovered only those three. The [direct elimination control](audit.py)
found every available distinction. It matched all 2,944 answers
with 80 fewer taps summed across the 23 partial-port recipes.
This control is exact for the dimension and makes no minimum
cost guarantee. The counts charge one use of each recipe.
The shared calibration cost 22,264 clean records and 20,728
detector conversions. The largest record contained 4,257 bits.

Halving the independent repeat directions produced multiple
remaining dimensions on all 21 settings with repeat variation.
The other three had no variation to remove. Introducing a repeat
that changed a detector was caught in all 24 cases. In a
separate exhaustive [three-bit test](micro.py), the final reader
reported 470 missing ports, 280 unique readings, 256 already
visible cases and 50 multiple cases. Direct enumeration agreed
on all 1,056.

## Reproduction, limits and next question

[FormalGen and Lean](Sensor.lean) verified four conditional
facts about repeat invariance, separability, comparing equal
detector classes and loss of information. They do not verify
the search or the simulator. Each .holo transfer verifies
byte restoration. Run `python -B run.py check` with the Lab
interpreter, Lean 4.35.0 and system `python3` with Stim 1.16.0
on PATH. The first scoring invocation passed unpacked numeric
bytes to an API that treats bytes as packed. Converting that
input to Boolean values fixed the scorer before it produced
any scores. All frozen proposals were unchanged.

The results concern deliberate readout perturbations in a
classical simulator. The tested measurement identifies a
relative effect within a detector class. It neither reconstructs
a general unknown error nor demonstrates a new physical channel.
A further limitation is visible in the [costs](scores.json).
The learner found a feasible representation. Can it now detect
when a cheaper equivalent measurement exists and redesign its
search without ever consulting the hidden answer?

carrier: catalytic_tape
geometry: repeat variations inside a detector class, observable using only the available taps
tape-native loop: carry ambiguous families and executable sensor recipes across a borrowed buffer and verify exact restoration
repro: python -B run.py check
hardware dependency: none
