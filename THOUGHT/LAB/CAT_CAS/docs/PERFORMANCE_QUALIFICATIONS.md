# What the three performance runs measured

**Evidence addendum · 2026-12-16 · reviewed at `3d3d4794f`**

These qualifications apply when citing the original runs. The measurements
and receipts remain intact. No hardware, model or simulation was rerun.

## Gemma · cache size and decoding rate

The [run table](../2_substrate_expansion/10_catalytic_kv_cache/REPORT.md#L23)
records 9.73, 8.81 and 8.51 tokens/s for baseline, spatial and full catalytic
caches. Full catalytic throughput was **12.5% lower** than baseline in this
run. The reported cache footprint fell from 4,230 to 480 KB. The generated
tokens matched the baseline at only 2% of positions in the full case. This
single sequence cannot establish equivalent output quality or throughput.

The [timer](../2_substrate_expansion/10_catalytic_kv_cache/run_gemma_experiment.py#L45)
includes the initial prompt step and stops before each token's host read.
Pending GPU work can fall outside the interval. For a speed comparison,
separate prefill from decode, synchronize timed GPU work, alternate run order
and report repeated paired measurements across prompts with a quality check.

## Eigenmode · reuse across sequential sessions

The [three-session demo](../2_substrate_expansion/12_structured_tape_acceleration/eigenmode_caching.py#L154)
calls one worker at a time. The [report](../2_substrate_expansion/12_structured_tape_acceleration/PUSHED_REPORT.md#L10)
records roughly 9.6 ms cold and 2.5 ms warm. This demonstrates reuse on that
traversal. The printed ratio uses the first warm run. The saved FLOPs are
an operation count estimate. No experiment here measures 100 concurrent
agents or establishes zero marginal cost. For scaling, compare repeated runs
at increasing concurrency with cache enabled and disabled, checking identical
outputs, latency, memory and total throughput.

## V13 · concurrent VM overlap

The [V13 record](../active/birth_of_a_compass/neon_compass_aids/knowability_bridge/unite_4pillars_grand_v13_results.json)
and [V15 summary](../active/birth_of_a_compass/neon_compass_aids/knowability_bridge/VAULT_AUDIT_V15_MASTER_REPORT.md#L20)
use the word speedup for the following ratios.

| Batch | Sum of concurrent VM durations | Elapsed batch time | Average overlap |
|---|---:|---:|---:|
| SAT | 31.553 s | 3.867 s | 8.16 |
| Expanders | 14.173 s | 1.315 s | 10.78 |

The [orchestrator](../active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v11_modular_core/v13_12core_kvm_orchestrator.py#L132)
divides summed concurrent durations by batch time. Its efficiency percentage
divides that ratio by the job count. Both describe overlap. To measure speedup,
time the same jobs serially and in parallel under matched conditions, compare
wall times over repeated runs and verify equivalent outputs in each run.
