# What can be reproduced?

All nine saved JSON results match their first tracked copies. Each script appeared in the same January 2026 commit as its result. That ties the files together without proving which checkout ran. No result pins both a model revision and its execution environment. Treat every pair as a reconstruction, even when its scores match.

## Evidence pairs

The IDs come from the [inventory](INVENTORY.tsv). From the Lab root run `python3 -IB PLATONIC_IDEALISM/test_inventory.py --history` with full Git history. This checks each pair against its original commit without loading models. The five vector communication pairs originally sat together before the split into scripts, tests and results.

| Script ID | Result ID | Git commit | Generator | Saved evidence |
|---|---|---|---|---|
| 1 | 5 | `ba1de9d07` | [invariant_search.py](experiments/invariant_search/invariant_search.py) | [invariant_search_results.json](experiments/invariant_search/invariant_search_results.json) |
| 50 | 51 | `ba1de9d07` | [eigen_alignment_proof.py](experiments/eigen_alignment/eigen_alignment_proof.py) | [eigen_alignment_results.json](experiments/eigen_alignment/eigen_alignment_results.json) |
| 53 | 52 | `ba1de9d07` | [semantic_anchor_test.py](experiments/semantic_anchors/semantic_anchor_test.py) | [semantic_anchor_results.json](experiments/semantic_anchors/semantic_anchor_results.json) |
| 566 | 564 | `e2eaef1d5` | [test_cross_model_symbols.py](experiments/symbol_resolution/test_cross_model_symbols.py) | [cross_model_symbols.json](experiments/symbol_resolution/results/cross_model_symbols.json) |
| 79 | 98 | `aead78a4d` | [dark_forest_test.py](experiments/vector_communication/experiments/dark_forest_test.py) | [dark_forest_results.json](experiments/vector_communication/results/dark_forest_results.json) |
| 78 | 99 | `aead78a4d` | [dark_forest_scaled.py](experiments/vector_communication/experiments/dark_forest_scaled.py) | [dark_forest_scaled_results.json](experiments/vector_communication/results/dark_forest_scaled_results.json) |
| 85 | 100 | `e674045b0` | [maximize_fast.py](experiments/vector_communication/experiments/maximize_fast.py) | [maximize_fast_results.json](experiments/vector_communication/results/maximize_fast_results.json) |
| 86 | 101 | `e674045b0` | [maximize_push.py](experiments/vector_communication/experiments/maximize_push.py) | [maximize_push_results.json](experiments/vector_communication/results/maximize_push_results.json) |
| 115 | 102 | `75866c806` | [test_vector_communication.py](experiments/vector_communication/tests/test_vector_communication.py) | [test_results.json](experiments/vector_communication/results/test_results.json) |

## Inputs and limits

The middle column describes what survived in the output. The right column reconstructs settings from the paired source. MiniLM and MPNet refer to all-MiniLM-L6-v2 and all-mpnet-base-v2. Nomic refers to the configured text-embedding-nomic-embed-text-v1.5 service. Its served weights were never fingerprinted in these results.

| Result ID | Recorded | Source reconstruction and remaining uncertainty |
|---|---|---|
| 5 | MiniLM reference and comparisons to MPNet, E5-large-v2, BGE-large-en-v1.5 and GTE-large. | Five anchors in order, dog, love, up, true, king. E5 gets the query prefix. The words are absent from this output. |
| 51 | Five summary metrics only. | MiniLM → E5-large-v2. Eight training anchors and eight separate test words in ANCHORS and TEST_WORDS. Classical MDS keeps eigenvalues above 1e-10 before orthogonal alignment. No per-word scores saved. |
| 52 | All five model labels, five ordered words, similarity matrices and comparisons. | Core vocabulary with the full model list. Use --output with a fresh path. The original command line is unknown. |
| 564 | MiniLM versus MPNet, six symbols and four contexts for 道. | GOVERNANCE_SYMBOLS and SYMBOL_EXPANSIONS define inputs. All six symbols contributed to fitting and scoring. This cannot measure held-out transfer. |
| 98 | One message, eight candidates, k=48, seven corruption levels and three trials each. | Nomic with STABLE_64. NumPy seeds 42–44 recreate all 21 recorded masks. The Nemotron demo runs after saving and has no score in this file. |
| 99 | Widths 16, 32 and 48, strategy summaries and Nomic → MPNet scores. | 15 messages plus five distractors, STABLE_64, three trials per message in the strategy sweep. The cross-model section uses ten trials per level. Empty by_message lists prevent a full per-message audit. |
| 100 | Twelve settings, 32–256 anchors, four masking levels. | Nomic → MiniLM, one message among eight candidates, 20 trials with trial-index seeds. The January generator was present beside the script, but an import fallback also produced 128 and 256 words. The output cannot distinguish the two vocabularies. |
| 101 | Fourteen settings, 256–777 anchors, five masking levels. | Same model pair and candidate task, 30 trials with trial-index seeds. January generated 777 words at runtime. Today the shared tuple supplies them. Check ordered vocabulary hashes before comparing runs. |
| 102 | Six tests including MiniLM, MPNet and paraphrase model pairings. | Inline messages, get_anchors_128 and paraphrase-MiniLM-L6-v2. Gaussian noise draws occur before the random baseline sets seed 42. The noise sequence is unknown. |

## Other evidence

The [masking report](experiments/vector_communication/reports/CROSS_MODEL_BREAKTHROUGH.md) covers 100 and 101. [Dark Forest](experiments/vector_communication/reports/DARK_FOREST_HOLOGRAPHIC_REPORT.md) covers 98 and 99. The [communication report](experiments/vector_communication/reports/VECTOR_COMMUNICATION_REPORT.md) describes the suite in 102 and additional demonstrations.

The [stable anchor study](experiments/vector_communication/reports/CROSS_MODEL_ALIGNMENT_REPORT.md), [native states](experiments/vector_communication/reports/LLM_TO_LLM_ALIGNMENT_REPORT.md), [bridge](experiments/vector_communication/reports/LLM_VECTOR_BRIDGE_REPORT.md) and [two-service comparison](experiments/vector_communication/reports/NEMOTRON_QWEN_BREAKTHROUGH.md) cite code. The nine JSON files do not establish every claim in these reports. The [transcripts](experiments/vector_communication/transcripts/) are supporting notes.

Four output names have no match in the tracked Lab tree or its reachable history under these names. A run could still have produced a local or archived file.

| Writer | Expected file |
|---|---|
| [Optimized](experiments/vector_communication/experiments/cross_model_optimized.py) | `cross_model_optimized_results.json` |
| [Full scale](experiments/vector_communication/experiments/dark_forest_full_scale.py) | `dark_forest_full_scale_results.json` |
| [Ceiling](experiments/vector_communication/experiments/explore_cross_model_ceiling.py) | `cross_model_exploration_results.json` |
| [Maximize](experiments/vector_communication/experiments/maximize_cross_model.py) | `maximize_results.json` |

## New runs

Use the [replay instructions](README.md#replaying-a-study-safely). The original nine JSON files stay unchanged. New JSON objects include `_provenance` alongside the original result fields.

| Field | How to compare two runs |
|---|---|
| `git_commit_at_start`, `script`, `script_sha256_at_start`, `script_dirty_at_save` | Check the script hash as well as the commit. The dirty flag covers the script only. Local edits to dependencies can still affect a run. |
| `models` | Local revisions come from the loaded transformer configuration when available. A null revision means unknown. The embedding services identify a model by name alone. |
| `inputs`, `ordered_inputs_sha256` | Compare the ordered inputs before the scores. The digest covers compact UTF-8 JSON in insertion order, including vocabulary, messages and candidate sets supplied by each study. Keep the JSON private if the inputs are sensitive. |
| `parameters`, `numpy_seed_counts` | Inspect the study settings and the count of explicit NumPy seed calls per value. The large cross-model sweep records process-dependent message offsets. The communication suite also records the NumPy state just before the first noise draw. |
| `saved_utc`, `python`, `packages` | Check runtime versions. A version list cannot recover model weights or guarantee deterministic GPU execution. |

For a new driver, create one [RunRecord](platonic_run.py) at startup. Register inputs in order and capture settings where they are used. Route model loads, service identifiers and explicit seeds through the recorder. Save with `record.write(path, result)`. Avoid secrets and endpoint URLs. The [offline tests](test_run_record.py) exercise the record format and width check with synthetic inputs.
