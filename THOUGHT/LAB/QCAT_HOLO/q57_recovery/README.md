# 📌 Q57 · What survives when four sites disappear?

Research-Gate: diagnostic finite result for qch-recovery/001. STOP_LOCAL_TUNING.

**The predictor chose the safer layout on all 36 new encoders.** It needed
the values of the gates along the paths leading to the damage. It never
built the entire encoded state. The simpler vector calculation also made
all 36 choices. The smaller working representation paid off at 64 sites.
Both 16-site panels missed the prespecified cost target.

[All decisions](DECISIONS.md) · [Goal](GOAL.md) · [Frozen test](PLAN.md)
· [Lab registration](../../_research/gates/qch-recovery/001.plan.json)
· [Gate result](../../_research/gates/qch-recovery/001.result.json)
· [Scores](scores.json) · [Paired costs](pairs.json)

## One decision the wiring cannot make

Erase four neighboring sites on a 16-site ring. Move that damage halfway
round the ring. The two choices leave the same amount of storage. The
graph, ignoring gate values, has a symmetry taking one loss to the other.
In every layer, rotate the children by half the layer width and their
parents by half the parent width. This preserves the binary connections
and every neighboring pair that mixes sites. At the root it swaps the two
children. An unweighted cut invariant must assign the same score to both.

Now keep **the same labeled sites** across two different encoders.
The table shows the actual overlap with the original entangled pair
after applying the decoder. A perfect return would score 1.

| 16-site burst case | Lose 7, 8, 9, 10 | Lose 15, 0, 1, 2 | Predicted safer loss |
| --- | ---: | ---: | --- |
| 3 | 0.914924 | **0.937904** | Second |
| 6 | **0.973806** | 0.688509 | First |

Even a rule using the site numbers would face the same inputs and
opposite answers. The first loss in case 6 preserves 28.53 percentage
points more fidelity. This extreme example illustrates a mechanism.
The panel averages below describe the draw.

## The information that matters

Start with a qubit entangled with an untouched reference. Each layer
splits every site into two and mixes neighboring branches. Ask which
gates could affect the **lost sites**. Work backward to find those gates,
then run forward on the reference and the relevant sites alone. Trace
out a site as soon as it cannot affect the loss. This is the backward
causal cone. The remaining information determines how the specified
decoder will behave on the surviving sites.

For a burst of up to four consecutive sites, the neighboring mixes can
extend the affected interval by at most one on either side. Up to six
consecutive child positions lie under at most four consecutive parents,
including across the wrap. The same bound applies again at the next
scale. Our two-site scattered masks also stayed within four active sites
at layer boundaries, checked for every possible starting position on
this ring. Widely scattered losses need not do so.

With the reference included, the forecast propagated a density matrix
of at most 32 by 32 between layers. It also used larger temporary
contractions. The largest tracked array held 16,384 complex entries.
At 64 sites, the competing pruned vector needed up to 2,097,152 entries.
Both avoided a full 65-qubit state. With fixed burst width and indexed
gates the number of relevant layers grows with log₂ of the ring size.
Drawing and validating the complete public encoder still costs work
linear in its number of gates. We charged it.

## Why this predicts the decoded channel

Let W hold the normalized encoded Bell amplitudes, with surviving strings
as rows and (reference, lost string) as columns. The decoder uses the
known encoder and mask only. For a thin singular value decomposition
W = U D V†, define P = U V†. Apply P† to the survivors and discard the
syndrome. The decoder may prepare a fixed state on unused input support.
No valid encoded input needs that branch because P P† W = W. This
holds column by column, so it also holds for superpositions.

The amplitudes after that step are

    P† W = V D V† = √(W† W).

The matrix W† W is the transpose of the reference and lost-site density
matrix in the chosen basis. The [forecast](forecast.py) takes its
positive square root. The [decoder](decoder.py) applies the survivor map
from the singular vectors instead. Both discard the lost and syndrome
registers and return the normalized two-qubit output. Its Bell overlap F
is the entanglement fidelity. Comparing all entries checks phase
coherence as well as the scalar score. This identity is for the fixed
decoder. We did not optimize over all recovery channels.

At 16 sites, the evaluator encoded the entire state using individual
wires and applied the decoder. It also repeated the base cases with a
second construction that retains all wires exiting the cone. The largest
difference was 2.70 × 10⁻¹⁵ or less. At 64 sites the independent evaluator
used that second construction, up to 21 qubits including the reference.
All omitted downstream operations together form an isometry J on the
exit wires. Replacing W by J W preserves W† W, and therefore the decoded
output above. The 64-site validation is a reduced simulation based on
this identity. It is not an independent full-state run or a hardware test.

## Results on the fresh draw

[Charter](GOAL.md) at `1a4cafe17`, protocol at `218ff0611`, all programs at
`d6e270ebd` and [forecasts](predictions.json) at `92658efb5` before opening
the [decoder results](outcomes.json). One [seed](draw.json), no fitting or
redraws. Selection compared the two placements before the independent
decoder ran. Both programs knew the encoding law and exact gate values.
Their numerical implementations and processes were separate. This tests
a prospective computation with known dynamics, with no learned transfer
or external blind referee.

| Damage | Correct choices | Mean F for a fair coin | Mean F chosen | All masks ≥ 0.95 | Mean absolute error floor for equal scores |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 sites, four consecutive | 12/12 | 0.918951 | 0.940464 | 4/24 | 0.021513 |
| 16 sites, two spaced five apart | 12/12 | 0.984612 | 0.988475 | 24/24 | 0.003863 |
| 64 sites, four consecutive | 12/12 | 0.993800 | 0.996363 | 24/24 | 0.002563 |

For a shared score on a pair, the least possible mean absolute error
is half the absolute gap, even with hindsight. The smallest observed
gap was 0.000347, above the frozen 0.00001 resolution. Of the 36 chosen
layouts, 28 reached 0.95. Four of twelve reached it on the first panel.
The second and third panels cannot establish two-class discrimination
at that threshold. The registered task was to predict the channel and
choose between layouts. The choices are paired within encoders.

All 72 base and 72 control channel forecasts agreed with the decoder to
within 2.8 × 10⁻¹⁵ by the larger of absolute F error and Frobenius error.
The preregistered tolerance was 2 × 10⁻⁷. The decoder's largest support
residual was below 2.8 × 10⁻¹⁵. Changing just the root isometry moved F by
0.019148, 0.005326 and 0.001749 on average in panel order. Changing
10–14, 11–13 or 92–100 gates entirely outside the first mask's cone
gave identical forecasts. The 16-site full decoder moved by at most
3.0 × 10⁻¹⁵ on that control. The 64-site reduced decoder omits those gates
by construction, so this last invariance has a weaker independent check.

## The full cost

Seconds per twelve encoders and 24 predictions. Medians of three cold
workers with rotated order. The pruned pure vector was the cheapest
correct rival in every panel. It shares the same causal geometry and
Gram identity. The comparison isolates the value of tracing out unused
wires early. Dense preparation on 16 sites was shared between the masks.

| Damage | Marginal | Pruned vector | Dense | Marginal / rival | Worst observed ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16, four consecutive | 0.577 | 0.565 | 0.704 | 1.021 | 1.347 |
| 16, two separated | 0.418 | 0.420 | 0.565 | 0.997 | 1.143 |
| 64, four consecutive | 0.465 | 0.946 | — | 0.491 | 0.665 |

The last column divides the slowest candidate by the quickest correct
rival observation. The gate required at most 0.90 in **every** panel.
The 64-site timing is promising on this draw. The all-panel economic
claim failed. Stop local tuning, preserve the small-case alternative and
do not infer a universal crossover point or a quantum speedup.

| Damage | Median CPU s, marginal / vector | Peak MiB, marginal / vector | Inside solve s, marginal / vector | Control s, marginal / vector | Decoder s, base + control |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16, four consecutive | 0.332 / 0.329 | 41.93 / 41.45 | 0.014 / 0.012 | 0.791 / 0.713 | 0.805 + 0.965 |
| 16, two separated | 0.370 / 0.359 | 41.88 / 41.38 | 0.016 / 0.012 | 0.468 / 0.449 | 0.774 + 0.986 |
| 64, four consecutive | 0.428 / 0.888 | 41.73 / 162.61 | 0.023 / 0.463 | 0.620 / 0.894 | 2.848 + 2.474 |

* The bill includes cold startup, imports, regenerating all gates from the
  public seed, checking isometries and hashes, constructing the cones,
  computation, checking the two-qubit output, serialization and exit.
  The inner solve is a subset of that bill. The gate inputs per base
  worker occupied 66,048, 66,048 and 287,232 bytes respectively. At
  64 sites the predictor used 25–33 of the 125 gates per mask. It still
  generated the others. Largest array sizes are logical counts. RSS is
  the largest process reading across base and control runs.
* The [forecast ledger](forecast_host.json) includes all methods,
  repetitions and interventions. It took 22.184 s. The [decoder ledger](decoder_host.json)
  including the small-case cross-checks took 8.897 s. [Grading](grading_host.json)
  took 0.577 s. Together these measurement stages took 31.658 s.
  The 38 workers used 25.072 measured CPU seconds including caller
  serialization, 5,135 request bytes and 860,803 response bytes.
  Grading used an additional 0.566 CPU seconds. The largest decoder
  reached 202.36 MiB. The grading process reported 447.51 MiB high-water
  RSS. These are separate process peaks, not simultaneous totals.
* The user-facing service predicts the recovery result. Decoder execution
  validates it and is billed separately. The measurement stages exclude
  Git, report writing, development, waiting and subsequent replay. The
  full replay reproduced all channel outputs and decisions, preserving the
  original timings. One finite draw and three cold measurements cannot
  establish performance under other host loads, codes, losses or decoders.

## Replay from the Lab root

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -W error -m unittest -v QCAT_HOLO.q57_recovery.test_q57
python3 -B -W error -m QCAT_HOLO.q57_recovery.trial verify
python3 -B -W error -m QCAT_HOLO.q57_recovery.trial replay
python3 -B -m QCAT_HOLO.q57_recovery.table
python3 -B -m _tools.research_gate --status | grep qch-recovery
```

[Grader](audit.py) · [Worker](worker.py) · [Circuit construction](circuits.py)
· [Opening record](attempt.json) · [Trial driver](trial.py).
The QCH experiment leaves the [FORMULA classical verdict](../../FORMULA/active/v2_3/q57_mera_holography/VERDICT.md)
and its verification mode unchanged.
