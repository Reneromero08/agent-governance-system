# Which sparse messages need three-way correlations?

12 December 2026 · SPECTRUM-01 · Independent follow-up to Compass `3653cf45`

**Keep the published seven-bit code for its existing alphabet.** Every
one of its 71 shapes has a unique pairwise correlation profile. A larger,
sparser alphabet gives a useful counterexample. Two additional statistics
separate all 230 sparse shapes. Under noise the improvement concentrated
on the ambiguous shapes, and the extra detail sometimes hurt.

**13 December follow-up** · [One fourth moment](OBSERVABILITY.md) now
replaces the two triple energies for the sparse alphabet. The replay checks
all original IDs, forecasts and scores. The full ternary census is unchanged.

## Why this test

The CAT_CAS vault's *Complex Toolset* points to [Q51 phase recovery](../_lib/qgt_lib/python/qgt_phase.py#L195).
[FORMULA Q51](../FORMULA/baselines/v1/questions/critical_q51_1940/tests/test_q51_bispectrum.py)
asked which distinctions survive a power spectrum. [Compass](../CAT_CAS/active/birth_of_a_compass/forecast_validation/TRANSFER.md)
needs an encoding shared by readers with no common clock origin, direction
or sign. The Q51 extension here is Python research in the QGT folder.
This test uses no native Tsotchke build.

For a word x on the eleven-site cycle, compute the sums

- C(d) = Σᵢ xᵢ xᵢ₊d for d = 0 through 5.
- T(a,b) = Σᵢ xᵢ xᵢ₊ₐ xᵢ₊ᵦ.
- E(a,b) = T(a,b)² + T(−a,−b)².

The sum removes dependence on origin. Reflection swaps the terms of E
and negation flips both third moments. Form the moments **per word**.
Averaging a word and its negative in Q51's bispectrum function cancels
the signal. For each of the 495 shapes in a pairwise collision, the
runner checks that the two-dimensional FFT of T matches Q51 and that
the opposite-sign average vanishes.

| Eleven-site alphabet | Words | Shapes | Distinct C | With E |
| --- | ---: | ---: | ---: | ---: |
| Five plus, five minus, one zero | 2,772 | 71 | 71 | 71 |
| Three plus, three minus, five zeros | 9,240 | 230 | 220 | 230 |
| All ternary words | 177,147 | 4,270 | 4,020 | 4,270 |

The sparse code uses offsets (1,2) and (1,3). The full census also uses
(1,5) and (2,5). These choices came from exploration of this finite domain.
The check compares the complete partitions with independent enumeration
of all 44 rotations, reflections and sign choices. It makes no claim for
other lengths. A zero denotes an unbiased component, not a lost reading.

## Forecast comparison

On fresh synthetic charts, both devices receive the exact calibration
prior. Each learns its own cycle. The sender sums noisy likelihoods over
the words in each class and sends the most probable class. The receiver
conditions its own posterior on that class. Both codes fit in **eight
bits**. The statistics classify candidate words in the dictionary.
They are not measured directly from the noisy readings.

The receiver gets 32 local trials. A separate control spends the sender's
entire budget on additional local data. Each trial costs 132 sensor bits.
Communication is counted separately. Prices integrate over all 1,254
unseen interventions of sizes 5–7, as in the published study. Entries
show percent of available Brier gain recovered, summed over the cohort.

| Cohort | Sender trials | Local 32 | Pairs | Pairs + triples | All trials local |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 uniform draws | 256 | 32.46% | 41.13% | 41.58% | 88.25% |
| 128 uniform draws | 2,048 | 32.46% | 48.11% | 48.59% | 100.00% |
| 160 collision cases | 256 | 30.90% | 31.51% | 33.04% | 89.22% |
| 160 collision cases | 2,048 | 30.90% | 39.08% | 43.03% | 100.00% |

The challenge repeats each of the 20 ambiguous shapes eight times with
fresh readings and names, keeping the same uniform prior on all 9,240
words. At 2,048 sender trials, the richer code won 106 of 160 comparisons.
It also fell below the healthy center 25 times versus 21 for pairs alone.
The paired mean gain difference was 2.77 × 10⁻⁶ with standard error
8.67 × 10⁻⁷. Among uniform draws there were 120 ties, five wins, three
losses and a mean difference of 3.39 × 10⁻⁷ with standard error
2.69 × 10⁻⁷. The challenge is deliberately enriched for collisions.
The table gives no reason to train a separate sender for one receiver.

## Reproduction and reuse

Run `../../.venv-linux/bin/python -IB _refactor/sparse_transfer.py --check`
from the Lab. [Runner](sparse_transfer.py) · [Recorded results](sparse_transfer.json)
· [Tests](test_sparse_transfer.py). Panel numbers start at 8,612,000.
The 256 and 2,048 budgets share prefixes. The comparison is exploratory.

[Clock signatures](../_lib/clock_signatures.py) use integer arithmetic.
[Likelihood grouping](../_lib/likelihood.py) is shared with
[COMPRESS-01](COMPASS_COMPRESSION.md). Each new device is checked against
the frozen Compass grouping table. The original Compass readers and QGT
files retain their original bytes.
