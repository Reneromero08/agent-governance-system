# Reversibility lives in the joint phase field

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B return_map.py --verify && python3 -B return_audit.py
Research-Gate: diagnostic exact inversion and stopped timing trial 015

[Prior decoder](BEND.md) · [Protocol](RETURN_PLAN.md) · [Guest](return_map.c) · [All costs](RETURN_TABLES.md) · [Decision](../../../../_research/gates/observer-minimum/015.result.json)

**Correction to trial 014.** Clipping a single pair of costs can merge
states. I extended that observation too far in describing the whole
motion as dissipative. On the binary inputs of that experiment, the
joint field of signed cost differences already determines the complete
received word. Even discarding all cost magnitudes leaves a reversible
nonlinear evolution. Reducing the field to the winning message and cost
loses information. A direct shortcut survives exact reversal.

## What actually reverses

Use the same signed parity patterns and edit cost as before. One sample
flip costs one. Inverting an aligned power-of-two block costs two.
Minimize cost, then pattern index k, then sign b, returning both cost and
message 2k+b. The input to recover is the received word. The earlier
four-way ambiguity about the original sender still applies.

Write q = sign(normal cost minus inverted cost), keeping zero as a
third value. A received zero starts at −1, a one at +1. At the first
layer nonzero differences have magnitude one. Afterward each has
magnitude two. Addition and subtraction of the two differences followed
by the old cap therefore give the following exact local rule.

    T(a,b) = (sign(a+b), sign(a−b))

| Input | Output | Input | Output |
|---|---|---|---|
| (−1,−1) | (−1,0) | (−1,0) | (−1,−1) |
| (−1,+1) | (0,−1) | (0,−1) | (−1,+1) |
| (+1,+1) | (+1,0) | (+1,0) | (+1,+1) |
| (+1,−1) | (0,+1) | (0,+1) | (+1,−1) |
| (0,0) | (0,0) | | |

The four swaps and one fixed point prove T squared is the identity.
It is nonlinear under ordinary addition. For example T(1,0)+T(0,1)
is (2,0) while T(1,1) is (1,0). Each layer applies T to disjoint
pairs. Undo the layers in reverse axis order, using T itself. This
works for every power-of-two length and every ternary starting field.
It assumes the specified equal nonzero magnitudes when deriving T from
the old costs. Arbitrary real amplitudes would not satisfy that step.

### Where the information disappears

The [independent enumeration](return_audit.py) found the following
numbers over every 16-bit word using the previous decoder's costs.

| What survives | Distinct observations |
|---|---:|
| Complete signed phase field | 65,536 |
| Vector of minimum costs alone | 2,249 |
| Winning message and cost | 174 |

For example, words with a single one at site 0 or site 1 both return
message 0 at cost 1. Their phase at index 1 is +1 and −1 respectively.
The largest class of identical terminal answers contains 2,944 inputs.
All 6,561 ternary fields on eight sites also invert exactly. These
counts concern stored observations. They do not imply that reading
the result destroys the underlying field.

## Retain cost as well

The full implementation uses N signed bytes and N initially zero cost
bytes. At stride s, for each i below s, pair i+j with i+j+s over
multiples j of 2s. Sum the following penalties across the pairs.

- Opposite nonzero signs add to L, the normal combination penalty.
- Equal nonzero signs add to R, the inverted combination penalty.
- The penalty is one at the first stride and two thereafter. A tie
  permits either sign without a penalty.

When the preferred signs disagree for a combination, exactly one side
must take its other phase. Its excess is that penalty. Capping lowers
only the higher cost. Thus the sum of minima from the previous level
plus the aggregate penalty is exactly the current minimum. Each
frequency needs just one running total across its blocks. Update in
this order while applying T to the phases.

    C[i+s] += C[i] + R
    C[i]   += L

Each new upper slot starts at zero for decoding. Reverse T to recompute
the penalties, then subtract L and finally subtract the recovered old
C[i] plus R. This triangular update is invertible modulo 256 even for
arbitrary initial charges. On actual decoding inputs every minimum is
at most 64 so the result never wraps. At the end the minimum and sign
determine both exact costs, including ties. The inverse needs neither a
history nor a source copy. The full state is a permutation of the joint
ternary and byte space. This statement concerns the mathematical state,
not every instruction, flag or discarded temporary in QEMU.

### Why direct can still skip the motion

The direct method can ask only for the winning message and its cost.
It can also retain invertibility on the inputs while skipping upper
layers. Encode each input octet as the eight minima and ternary digits
from the first three layers. Apply the prior direct upper lookup to
the digits for each low frequency. Read out the winner. A separate
lookup indexed only by the eight digits of each original group recovers
the received octet. The guest packs the restored bytes and clears the
remaining active encoding space. All 256 octets passed independent
inversion. The inverse table is defined for the valid images. Other
keys are unreachable in this version. This is a reversible encoding on
its domain, distinct from running the full permutation on arbitrary
ternary states. Both return paths execute in the timed guest.

## QEMU comparison

The unchanged direct arms use the prior eight-site table followed by
in-place continuation or the looped and fixed ternary reductions.
They have no state-return obligation beyond preserving the read-only
input and untouched tape. Direct never needs to materialize the final
field. The forward-only diagnostic measures the full reversible law
with the return omitted. It cannot win the comparison.

Each entry is the median of six within-boot ratios to the best direct
time. Below one favors the tested method. The compiled return won over
the full return in every pair. The last two columns reselect the fastest
eligible implementation on each side after adding verification.

| Sites | Family | Forward only | Full return | Compiled return ± spread | Common checks | All checks |
|---:|---|---:|---:|---:|---:|---:|
| 32 | Uniform | 4.439 | 8.147 | 2.413 ± 0.423 | 1.162 | 1.210 |
| 32 | Single flips | 5.237 | 9.935 | 2.628 ± 0.227 | 1.151 | 1.184 |
| 32 | Burst | 5.211 | 9.966 | 2.648 ± 0.085 | 1.156 | 1.187 |
| 64 | Uniform | 7.655 | 15.045 | 2.660 ± 0.502 | 1.200 | 1.260 |
| 64 | Single flips | 9.105 | 17.901 | 3.160 ± 0.125 | 1.225 | 1.284 |
| 64 | Burst | 9.126 | 17.938 | 3.121 ± 0.091 | 1.227 | 1.287 |

Spread is maximum absolute deviation from the paired median. Direct
won all 36 timing pairs, including when integrity checks were timed.
Even omitting the inverse did not erase the execution gap. The shortcut
is compatible with retaining the input. Invertibility alone imposes
no requirement to visit every intermediate state.

## Verification and cost boundary

- Frozen at fb211fe60. Six reduced-priority headless QEMU 10.2.1 boots,
  GCC 15.2.0, seeds 15361–15366. Each boot has 512 jobs per cell in
  rotated order, reversed on alternating boots. Use uniform words,
  planted patterns with N/8 single flips and N/32 aligned octet flips
  plus N/16 point flips. Host launch-through-exit totaled 2.935 seconds,
  excluding builds. The first build check expected unused axis shuffle
  tables. The compiler omitted them. The validator was corrected before
  the first boot. No guest runs were discarded.
- All methods passed 18,432 jobs and 18,432 complemented controls.
  The full forward state matched all reference costs. Both return
  methods recovered the input on each run. In separate guest checks
  the old cost differences alone recovered all 18,432 words. Cycling
  one final trit after observation prevented exact recovery on all
  18,432. Detection here uses the harness comparison to the known
  input. This is not a built-in error detector. Random ternary inputs
  with nonzero and wrapping charge tests also round-tripped exactly.
- Equal 256 clean bytes including 32 bytes of general registers. The
  full state reserves 128 within the 224-byte stack/work allocation.
  Largest full path bound including switch is 188 bytes. The compiled
  version needs only 64 active encoding bytes. Direct peak stack
  including switch is 180 bytes. Compiled inverse routines use tail
  jumps. Object inspection confirms neither inverse references the
  input. No dirty bits used. All 4,096 guarded bytes checked.
- Common read-only guest is 45,056 page-rounded bytes under 61,568.
  Writable segment 17,292 bytes including verifier and fixtures. Fixed
  tables occupy 25,989 bytes, including 6,561 for the inverse in
  addition to the [existing direct tables](BEND.md) without the unused
  148 shuffle bytes. [Generation](return_constants.py) runs 12 local
  inverse operations per eight-site key. No training or calibration.
- Task times include clearing, stack switch, loading and encoding,
  all phase and cost updates or table lookups, selection, output,
  inverse and return where applicable. Common checks compare the
  answer, input and guards. All checks also include inspecting
  restored memory or the diagnostic field. The extra comparison can
  consult the input only after return. Fixture and oracle construction,
  separate fault experiments, complementary runs, build-time tables,
  logging, boot and offline verification are outside job timings.
- [Replay](return_map.py) validates [guest logs](return_boots.json),
  resource limits, source hashes and [metrics](return_costs.json).
  [Independent audit](return_audit.py) uses enumerated flip sets,
  checks all small inverses and reconstructs the fixture signatures,
  [gate evidence](return_pairs.json) and paired ratios.

Stop local tuning. Preserving the complete field cannot, by itself,
make a shortcut for this fixed observation disappear.
