# Which Compass replies can share a detector update?

12 December 2026 · Independent follow-up to `bab99542` · COMPRESS-01

**Use the 507-group table when exact replay matters.** It reproduced every
forecast, alarm, stop and charge in 192 published sessions and 768 fresh
sessions. The 34-group table preserved all eleven directions, but it missed
two additional local faults in the fresh sample.

## Evidence across projects

The CAT_CAS vault's **♥ Holo Format** (§5) asks which distinctions survive
projection. [EIGEN_HOLO](../EIGEN_HOLO/holo/weights/docs/LAB_HISTORY.md#L249)
records the limitation of trying to restore a discarded direction.
[Missing Ticks](../CAT_CAS/active/birth_of_a_compass/missing_ticks/IDENTIFIABILITY.md#L46)
gave a case where pooling preserved the likelihood ratio. Here we ask which
replies give the same evidence about **every** allowed fault in
[Repair Geometry](../CAT_CAS/active/birth_of_a_compass/repair_geometry/NOISY.md).

* **507 groups.** Divide each integer row (b, J) by its greatest common divisor.
  With b positive, two primitive rows match exactly when J/b matches. For any
  estimate w their likelihood factors 1 ± (J/b)w are identical. Summing the
  probabilities within each group preserves the Fisher matrix. Check the
  ratios by integer cross multiplication and compare every rounded update.
* **34 groups.** Group by the signed changes predicted **before** sensor
  noise, assigning impossible images the zero vector. Sum the **noisy** rows
  in each group, then recompute the detector. This uses the learned basis
  and chosen probe. Only the scorer sees the hidden coordinate labels.
* **126 spacing profiles.** On the canonical chart [four distances and a
  count](CLOCK_SPECTRUM.md) recover the entire shape up to rotation and
  reflection. They leave just one of eleven fault directions here. We
  checked this control analytically and excluded it from detection.

| Groups | Rank | Relative Fisher information at the healthy center | Index + integer updates |
| ---: | ---: | ---: | ---: |
| 2,048 | 11 | 100% | 180,224 bytes |
| 507 | 11 | 100% | 48,712 bytes |
| 34 | 11 | 99.621% to 99.641% | 5,040 bytes |

The endpoints are generalized eigenvalues relative to the full detector.
Storage counts eleven int64 updates per group and one uint16 or uint8
index per thresholded word. These figures exclude likelihood rows, model
construction, Python overhead and trial data. All arms still read **132
sensor bits per trial**. No inference speed or sensor savings were measured.

## Paired forecasts

The original designed probe, block size, alarm, estimator and synthetic
world are fixed. Replay panels 0–31 against the frozen forecasts and scores.
Use new panels 1,200,000–1,200,127, each with six cases. Check matching
sensor paths and tape receipts at both fixed budgets. Score all 1,254
unseen settings of sizes 5–7. This is an exploratory comparison with
the original exact calibration prior. It does not use the paid calibration
panels or test a change of noise model.

The table shows the fraction of available Brier gain recovered after
2,048 trials. Each row covers 128 fresh sessions. A healthy case has
zero available gain.

| Case | Full and 507 | 34 | Alarms, full and 507 | Alarms, 34 |
| --- | ---: | ---: | ---: | ---: |
| Balanced | 98.4962% | 98.4964% | 128 | 128 |
| Local | 65.1771% | 63.7500% | 106 | 104 |
| Even | 98.4348% | 98.4303% | 128 | 128 |
| Odd | 98.5754% | 98.5748% | 128 | 128 |
| Mild | 90.4934% | 90.4454% | 128 | 128 |
| Healthy | — | — | 0 | 0 |

For balanced faults, the paired difference in raw Brier gain (34 minus
full) was +2.05 × 10⁻¹⁰ with standard error 6.61 × 10⁻⁹. For local faults
it was −1.65 × 10⁻⁷ with standard error 1.04 × 10⁻⁷. The local alarms
also fell from 29 to 28 in the 32 published cases. Treat this as a reason
to test weak faults again before deploying aggressive pooling. Neither
a general loss nor equivalence follows from these sample differences.

## Replay

From `THOUGHT/LAB`, run
`../../.venv-linux/bin/python -IB _refactor/compass_compression.py --check`.
The [runner](compass_compression.py) compares the complete [receipt](compass_compression.json),
including the paired forecast digests, 256-trial and first-stop results,
and unrounded rational gains. It reads the original sources without writing
to any experiment directory.

Use [rank_mod](../_lib/modular_rank.py) for new integer measurement tables.
It reduces before converting large counts to int64. A full column rank
modulo a prime certifies full rational column rank. A deficient modular
rank alone does not certify a rational deficiency. [Tests](test_compass_compression.py)
compare both checksum-pinned originals, which remain intact.
