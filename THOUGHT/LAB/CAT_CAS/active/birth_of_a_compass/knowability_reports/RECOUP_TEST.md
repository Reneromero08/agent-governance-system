# Catalytic Scientist VI · Can an experiment become a repair?

FRAME: readout
OFF-FRAME: exact loan return across a CatOS model change
CARRIER: catalytic_tape
REPRO: bash recoup.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a learned failure measurement into a portable recovery experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace and coding interface, no hardware or space bound

Research-Gate: diagnostic preregistration of compass-counterfactual/090.

[Interchange](interchange.md) exposed a real failure of crossed undo.
The [board](../../../../_refactor/handoffs/COMPASS-20261226033933.md)
asks whether recovery is possible without retaining the original model.
This is one fresh trial. No ranking of holdout traces, hardware launch,
installed model changes or tuning of any earlier panel.

## What the recipient has

An observer inherits an outstanding reversible loan after CatOS V5
promotion to FP32 storage. Given the final tape, conditioning sequence,
public architecture and remounted FP64 block B with the FP32 values,
recover every starting tape exactly. The sender had model A and can
also run B. A sender can revisit intermediate values by undoing its
own loan. The experiment may retain these states for scoring. Count
workspace. The test concerns transmission, with no small-memory claim.
The receiver gets no seed for the tape or weights, original generation,
original trajectories, correction targets, sender program state or
codebook outside the charged records. Model-based alternatives may
reconstruct A only from the bytes they pay for. If A is already
available, using it directly is the zero-message solution.

Use production EigenBuddy ContinuousShearSL4BlockV4, three conditioning
coordinates, hidden width 12, translation off, native default bounds
and Q16. The two calibrated sides run CPU doubles. Use real V5
put_state_dict and CatOSHoloV5Vault.try_promote followed by cold
mount. Seed Torch CPU with the listed number before construction.
For unknown FP64 weights resample the trainable linear layers once
from their native distributions using independent OS draws per
entry. Take a uniform double per entry from 52 bits at bin midpoints.
Use the inverse normal CDF for the final weight with the native standard
deviation. Preserve the zero final bias and deterministic basis. These
are untrained software captures. Archive lossless A in V5 for the
judge and read-only replay. No new random captures on replay. Read B
from the promoted generation. Reuse no observed panel or older model.

NumPy default_rng(seed), one full standard normal array of shape
(N,T,3) times three, then integer starting tapes in [-524288,524288]
inclusive, width twice d, divided by 65536. Each time step calls the
same block with a new conditioning. Check discrete states against native
step_forward and step_inverse. Borrow, disturb, extract, restore and
verify. Hardware dependency none.

| Role | Seeds | Block | d | T | N per seed |
|---|---|---|---:|---:|---:|
| Learn | 112090 | ordinary | 4 | 4 | 2048 |
| Select | 113090 | ordinary | 4 | 4 | 1024 |
| Test | 114090, 115090 | euler4 unitary | 5 | 3 | 1024 |
| Test | 116090, 117090 | analytic_2x2 unitary | 6 | 5 | 1024 |

## Supplied tools and learned choices

Work backward from the transmitted endpoint, testing cuts at whole
trajectory, block, two shears and one shear. After each segment B
estimates the previous state. Encode the signed integer correction
needed to make that state exact before proceeding. Only include
coordinates written by the segment. At a single shear the source
half is unchanged. Keep even the nominal zero fourth shear in the
segment schedule. For a coordinate touched several times, expose
the final update to it in the reverse execution. This receiver-side
instrument has the six scalar channels of 089 in their original order
using the current reverse state before subtraction. Use z in lattice
units, its rounded value q, active norm in real units, destination
in lattice units, conditioning norm and column norm. Add registers
from the [089 policy](interchange.holo), SHA256
03fefd3927da66098db05ec9d4ecfd02ef0b399a7e62a4abd32843492e0c7116,
executed on these receiver columns. Allow signed and absolute versions
of each register. Do not give the learner a margin or sign heuristic.

Within each cut choice, start with a single context. Let the program
ask a binary question on one register and learn both threshold and
destination leaf from failures. Minimize ideal four-symbol coding
length under independent empirical frequencies with a 56-bit
penalty per split. Consider midpoints between adjacent distinct sorted
values after reduction to float32, at least 16 samples each side.
Pick the largest positive saving, stable feature order on ties, at
most 12 splits per tree. Reuse the new partition to generate further
questions. Compare all four resulting codes, including the unsplit
version of each, by actual selection bytes, earlier and simpler on
ties. Freeze the elected program before generating either target.
Run the same controller with no inherited registers and with residual
labels rotated by one tape within each calibration segment, including
selection. Byte costs of using a program apply even on collapse.

Use one matched, 256-byte CAT_CHAT vector per learned policy per panel,
with a second frame check in the harness. Pack compact instructions,
thresholds, topology, schedule and any imported code exactly. No free
target context table. Seal the fitted controller in V5 and mount before
deployment. No neural update is assumed. The change under test is
executable memory. FormalGen should check the algebraic guarantee for
successive repairs separately from observed numerical correctness.

## Wire and controls

Encode each capture in reverse segment order and row-major within each
segment. Use an adaptive four-symbol arithmetic code, per-context counts
initialized to one each with additive increments of two, for 0, +1,
−1 and escape. Send escapes as exact signed 64-bit values. Charge byte
padding and record lengths. Start counts afresh per capture and use
one continuous stream across its segments. A constant envelope with
public shape and shared endpoints need not be transmitted. Count one
procedure byte per panel for fixed procedures. Report lengths, executable
programs and receipts. Require actual independent decoding from the
serialized messages. Test the unassisted inverse, withhold the learned
questions, delete imported operations, shuffle the consequences and
roll back to lossless A.

Give a fixed expert individual-shear correction with distance from
the nearest half-integer, stratified by residual direction and a
clipped logarithmic bin. Include unscaled, divided by input norm,
input times conditioning norm, or column norm. Use floor(log2(distance
/ scale)) clipped to [-20,4], floor scale and distance at 1e-12.
Include unconditional adaptive codes at every cut, raw int64 tape
transport, and sending all lost model precision per capture. For
the latter, transmit the signed difference of the FP64 and lifted
FP32 bit patterns in 30 bits per unknown nonzero weight, with raw
fallback if necessary. Recreate the architecture's fixed zeros and
basis directly. Also price ordinary lossless compression of end
residuals and the original tapes. Report any superior alternatives.

Score the total bytes per panel. Include the full learned frame once
per family. Communicate records without file-system overhead. Count
all training, selection, verification, memory, timing and bank costs
separately. A capability pass requires an exact return on every tape,
at least 64 unassisted failures per panel, a learned question and
a verified bank and channel. Require the 32-byte intervention and a
16-byte advantage over the strongest rival for the research gate.
One trial and deterministic audit only. A failure retires both panels.
