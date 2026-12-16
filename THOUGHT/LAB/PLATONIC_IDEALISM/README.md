# Platonic Idealism

[**Geodesic inertia and shared computation**](../_research/neo_geodesics/README.md) · [Q38 findings](../_research/neo_geodesics/Q38.md) · [Goodfire paper](../_research/neo_geodesics/GOODFIRE_PAPER.md) · [Anthropic workspace and J32](../_research/neo_geodesics/WORKSPACE.md). Includes the frozen receiver direction audit and original sources.

[**Plato’s Key and NEO**](../_research/neo_geodesics/PLATOS_KEY.md) · [Full Stanford article with chart data](../_research/neo_geodesics/PLATOS_KEY_PAPER.md) · [Original HTML](../_research/neo_geodesics/sources/platos-key.html.gz)

[**Guarded Qwen and shared J-space**](NEO_GUARDED.md) · [Frozen receiver transfer](NEO_GUARDED.md#12-transfer-results-and-limits) reached 81.41% with aligned MPNet, 50.45% without alignment and 86.57% with Qwen. A [separate direct probe](NEO_GUARDED.md#13-where-the-lost-accuracy-went) preserved all 32,768 signs after inversion. Includes the [earlier blind test](NEO_GUARDED.md#10-blind-reconstruction-results) and [MPNet diagnosis](NEO_GUARDED.md#8-why-mpnet-changed-16-signs). Neo3000 f6eb2b6.

[**NEO on V15 dirty tape**](NEO_V15.md) · A byte-exact Qwen gate substitution and a separate shared J test with two receivers. Includes rollback, abstentions and the failed compact factors.

[**Shared J and private questions**](JSPACE.md) · CatCAS, tokenizer-free Qwen and two frozen receivers. Compare the failed block-four transplant with fresh pre-attention reconstruction. Replay from Neo3000.

[**NEO Relay blind replication**](RELAY.md) · Fresh bearings, three disjoint Qwen → MiniLM image tests, model bypasses and V14. Run the audit from Neo3000.

[**NEO Relay technical report**](NEO_RELAY.md) · Evidence audit, the position-only shortcut and the isolated-query protocol. Run the commands from Neo3000.

[**NEO · HOLO weights and model communication**](HOLO.md) · Archive locations, measured failures and CatCAS tests.

**Can two models recover the same meaning from different coordinates?** Start with the [Universal Semantic Anchor Hypothesis](semantic_anchors/01-08-2026_UNIVERSAL_SEMANTIC_ANCHOR_HYPOTHESIS.md), then pick the measurement that could falsify it.

[Where the rest lives](WHERE_TO_FIND.md) · [File inventory](INVENTORY.tsv) · [Result provenance](REPRODUCIBILITY.md) · [Evidence and replay](#reading-the-evidence)

## Platonic Idealism ↔ Catalytic Computing

[Follow the eight research connections](CATALYTIC_COMPUTING.md) from four hidden signs to a recovered tesseract. The guide separates what observers can learn, which implementations they share and how to test whether a reusable workspace helps.

## Pick a study

| Question | Experiment | Original evidence |
|---|---|---|
| Which geometric quantities survive a model change? | [Invariant search](experiments/invariant_search/invariant_search.py) | [Rankings and comparisons](experiments/invariant_search/invariant_search_results.json) |
| Can we align two coordinate frames? | [MDS and Procrustes](experiments/eigen_alignment/eigen_alignment_proof.py) | [Measurements](experiments/eigen_alignment/eigen_alignment_results.json) · [January 8 report](semantic_anchors/01-08-2026_EIGENVALUE_ALIGNMENT_PROOF.md) |
| How stable are the anchor distances? | [Semantic anchor test](experiments/semantic_anchors/semantic_anchor_test.py) | [Model comparisons](experiments/semantic_anchors/semantic_anchor_results.json) · [Literature review](semantic_anchors/Overview%20of%20the%20Universal%20Semantic%20Anchor%20Hypothesis.md) |
| Do aligned symbols preserve meaning? | [Cross-model symbol resolution](experiments/symbol_resolution/test_cross_model_symbols.py) | [Six-symbol run](experiments/symbol_resolution/results/cross_model_symbols.json) |
| Can a receiver identify the message? | [Vector communication](experiments/vector_communication/README.md) | [Experiments](experiments/vector_communication/experiments/) · [Tests](experiments/vector_communication/tests/) · [Reports](experiments/vector_communication/reports/) · [Results](experiments/vector_communication/results/) · [Transcripts](experiments/vector_communication/transcripts/) |

## Reading the evidence

- **January 8, 2026.** The MiniLM → E5 demonstration raised mean cosine similarity from −0.0053 to 0.8377 on eight test words. The [later ESAP guide](../EIGEN_HOLO/eigen_buddy/docs/ALIGNMENT_README.md) separates cosine gain from neighborhood recovery and explains the overlap between anchor and evaluation data in the larger benchmark.
- **January 10.** The symbol run fitted and scored the same six symbols. The reported 0.9936 measures fit on those examples. The 51.6% figure uses a reduction in normalized distance variance as an entropy proxy. Transfer to unseen symbols and communication savings remain open questions.
- **January 16–17.** The [masking sweep](experiments/vector_communication/reports/CROSS_MODEL_BREAKTHROUGH.md) and [scaled study](experiments/vector_communication/reports/DARK_FOREST_HOLOGRAPHIC_REPORT.md) use different receivers and candidate sets. A highly correlated spectrum can coexist with failed retrieval.
- **December 14.** [Rotation control](../_refactor/handoffs/BOARD-20261214050510.md) shows why within-set neighborhood overlap can stay perfect even with shuffled pairings. For a new test, hold out disjoint pairs and compare raw, fitted and shuffled cross-frame retrieval in both directions.

## Offline checks

From the Lab root, run `python3 -B PLATONIC_IDEALISM/test_inventory.py`. This checks the Git file list against the inventory, follows both pre-split and recent aliases, and checks links and saved evidence without importing the experiments. The [shared vocabulary test](../_lib/tests/test_formula_anchors.py) checks the 27 FORMULA readers separately.

## New results

The [shared writer](platonic_run.py) adds one `_provenance` field to each JSON result. See [what it records](REPRODUCIBILITY.md#new-runs) before comparing runs. Consumers that iterate through score keys should skip that field. Use one process per study.

## Replaying a study safely

Use a fresh disk-backed run directory for each replay. From there, invoke the script by absolute path. Agents should use an allocated Scratch payload. The twelve fixed-name JSON writers now save in the working directory, including symbol resolution and vector communication. The semantic anchor study only saves when given `--output`. Use a fresh filename there too.

All thirteen writers exclusively create the destination. If it exists, even as a symlink, the save fails with `FileExistsError` and leaves it untouched. Check the destination before starting an expensive run because the collision check happens at save time. Serialization finishes before file creation. An interrupted disk write can still leave a partial file. Use a fresh directory for retries.

Model downloads and configured service calls are still possible. Automatic pytest discovery skips the historical experiment tree. The [inventory](INVENTORY.tsv) records hashes at migration time, before these writer changes.

The [fast sweep](experiments/vector_communication/experiments/maximize_fast.py) uses the generator when it is on the import path and otherwise builds different 128- and 256-word lists. The January scores identify sizes alone. New results include the ordered words. Both sweeps use the [same masking loop](masking_sweep.py), which refuses a vector whose width differs from the requested k.
