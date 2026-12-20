# How much time does a displaced observer save?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B run.py --verify
Research-Gate: diagnostic completed comparison with no qualifying speedup

**Keep direct centers.** Fewer readings helped the median only when 64
answers shared a calibration and the converter used dedicated thresholds.
Even there the paired observer lost one boot out of six in each family.
[The frozen test](PROTOCOL.md) required at least 5% less time after
uncertainty in every row. None cleared it. Stop this tuning lane.

| Lengths | Answers per pilot | Direct ticks | Paired ticks | Paired time change | Uncertainty (pp) | Uniform time change |
|---|---:|---:|---:|---:|---:|---:|
| 10–17 | 1 | 275.49 | 296.31 | +5.0% | 15.5 | +50.0% |
| 10–17 | 64 | 221.56 | 195.48 | −11.9% | 15.7 | +8.9% |
| 11–18 | 1 | 262.15 | 282.58 | +8.2% | 11.9 | +53.2% |
| 11–18 | 64 | 207.72 | 190.58 | −9.3% | 10.3 | +11.2% |

Ticks are medians per answer from fenced guest TSC reads. Changes use
medians of within-boot ratios, so dividing the displayed medians can differ.
Uncertainty is the largest deviation from that median in percentage points.
Uniform compares the two uniform implementations. Guest timings include
emulation and scheduling noise. Six fresh boots used the same two mathematical
families as the earlier study, with new case order and interior errors.
They test repeatability within these families.

## What the observer pays

* Direct takes eight center readings and eight decisions. It tolerates
  all three displacements without calibration. Paired takes four readings
  and eight decisions using twelve possible cut values, plus one three-way
  pilot with two comparisons per block. Total acquisitions per answer
  are 5 or 4.015625. Six fractional placement bits allow the correction.
* Both use 32-bit integer arithmetic at scale 786432 for the full sensor
  response. Dedicated cuts include the reference algebraically. Uniform
  conversion explicitly subtracts it and divides into bins on [−1,7).
  Direct produces eight one-bit codes. Paired produces four seven-bit
  codes for 10–17 or four six-bit codes for 11–18. This costs 28 or 24
  bits before decoding, plus a two-bit pilot category per block. The
  guest consumes codes immediately. No external serialization is modeled.
* A known reference byte 128 at the last length plus 21/64 supplies
  the pilot. This extends the prior scan and assumes a switchable reference
  and drift fixed over a block. Only the last mode contributes. The smallest
  separation between pilot centers is 0.530342, leaving just 0.015171
  margin to a cut after ±¼ error. The guest computes the noisy response,
  classifies it and offsets each pair by the inferred displacement.
  Costs cover software operations. Switching, settling and transport time
  outside this model remain unknown.
* The combined image uses 12,288 page-rounded read-only bytes out of 61,568.
  Direct and paired functions occupy 1,425 and 1,428 bytes with 140 and
  128 bytes of stack respectively. Uniform functions use 140 and 144
  stack bytes. The shared 48,672-byte writable segment includes a 16 KiB
  stack reservation and 32,256 bytes of test vectors and outputs.
  Neither arm uses dirty bits. All 1,024 guard words matched before
  and after the complemented-tape control.
* When the byte is already available, copying it took 8.74–9.94 ticks
  across row medians. The sensor comparison only makes sense when access
  is restricted to measurements. The restriction is by algorithm in one
  software guest. It provides no general computational or catalytic gain.

## Checks and replay

Each arm ran 1,769,472 timed reconstructions across six boots, four rows,
32 sweeps and 2,304 cases. Both corrected implementations and both direct
implementations passed every answer. Removing calibration caused 451–469
errors per sweep on 10–17 and 362–373 on 11–18. The noise is common
within each answer in the guest. The independent all-mode interval check
covers arbitrary bounded errors per reading by monotonicity, including the
pilot. The generator, output checks and tape checks are outside timing.
All six launches together took 1.369 seconds including boot and checks.

Run `python3 -B run.py --verify` here to check exact intervals, source
digests, every serial record, [paired scores](pairs.json) and the
[gate receipt](../../../../_research/gates/observer-geometry/001.result.json).
[Boot logs](boots.json) include tool versions, memory segments and ELF
hashes. Each serial row records family, period, arm (direct, paired,
uniform direct, uniform paired, copy, uncorrected), tick high and low
words, summed errors, complemented sweep errors and altered guard words.
The [guest](guest.c) uses the Lab headless profile via [run.py](run.py).
The measurement command refuses to overwrite this completed trial.
