# What pair spacing preserves on the Compass clock

12 December 2026 · Independent follow-up to AGS `e54765fb` · LAG-01

The CAT_CAS vault note **♥ Torus Is The Key** suggests looking for useful
Fourier structure. [EIGEN_HOLO](../EIGEN_HOLO/holo/compression/image/catcas_holo_image.py#L144)
ranks frequencies by energy. We test the full power spectrum of a binary
lap, without applying the image codec or truncating frequencies. The
[Lost Origin](../CAT_CAS/active/birth_of_a_compass/lost_origin/README.md)
follow-up proposes comparing counts, pair spacings and shapes.

## Exact test

For binary marks x on a circle, let C(d) = Σᵢ xᵢ xᵢ₊d with cyclic indexing.
C(0) is the mark count. The inverse DFT of the squared Fourier magnitudes
gives C. Both orientations have identical autocorrelation. All decisions
here use integer counts. A NumPy FFT checks the identity for all 2,048 laps.

| Sites | Words tested | Shapes up to rotation and reversal | Distinct full profiles |
|---|---:|---:|---:|
| 11 | 2,048 | 126 | 126 |
| 12 | 4,096 | 224 | 201 |
| 22 with eight marks | 319,770 | 7,440 | 6,830 |

On 11 sites, the five positive spacings count each distinct unordered pair
once. Their sum is k(k−1)/2 for k marks, so any four and k recover the fifth.
Enumeration verifies the resulting profile identifies the same classes as
[the existing site action](../CAT_CAS/active/birth_of_a_compass/missing_link/link_source.py#L82).
All ten fixed triples plus k leave 100 or 102 classes. For spacings 1–3,
masks 17 and 33 mark {0,4} and {0,5}. They merge despite differing shapes.
This minimality statement covers fixed subsets of these counts only.

The property fails at other sizes. At 22 sites the sets {0,1,2,4,6,7,9,10}
and {0,3,5,6,7,8,9,13} are unrelated by rotation or reflection and both
give (8,4,4,4,3,3,3,2,2,2,1,0). There are 540 double and 35 triple collisions.
The 22-site comparison concerns whole words, separate from observed 11-site laps.

## What a partial summary costs in prediction

We used the recorded [joint laws](../CAT_CAS/active/birth_of_a_compass/lost_origin/lap_law.py)
under a shared reset R and independent words I, after checking their integer
table hashes. At 12 reads per site and threshold 3, each pair costs 264 readings.
Pool only the named-lap rows. Keep the same 126 blind outcomes in every score.
Against the marginal forecast, the expected reduction in multiclass Brier loss
is Σᵣᵧ (Pᵣᵧ − Qᵣᵧ)²/Pᵣ where P and Q are the pooled R and I probabilities.
Their named and blind marginals agree. Round down each row at 10⁻²⁰ and add
one unit per row for the upper bound. Both endpoints agree with the original
[transfer record](../CAT_CAS/active/birth_of_a_compass/lost_origin/transfer.json).

| Named information | States | Brier gain under R |
|---|---:|---:|
| Count only | 12 | 0.0125144840 |
| Count and lag 1 | 32 | 0.0298435392 |
| Count and lags 1–2 | 64 | 0.0597392934 |
| Count and lags 1–3 | 102 | 0.0930800663 |
| Count and lags 1–4 | 126 | 0.1144014139 |
| Full shape | 126 | 0.1144014139 |

These are population forecasts with a known law and fixed measurement cost.
They do not establish cheaper sensing, learned discovery or generalization
to other corruption. Use three distances as a lossy control in a fresh study.
Require the four-distance forecast to match the full shape forecast exactly.

From the Lab run `../../.venv-linux/bin/python -IB _refactor/clock_spectrum.py --check`.
