# Shared Lab mathematics

From `THOUGHT/LAB`, use `ags-graph research "shared math" --kind reuse` for
three starting points. Keep the original implementation for historical
replays. Before comparing results, match the input representation, estimator
and numerical conventions.

[Complex Haar draws](numerics/haar.py) take a caller-owned NumPy Generator.
Use `haar_isometry` for Waves 5–8 and `haar_unitary` for Waves 6–8.
Wave 4 uses RNG-first `wave4_isometry` and rejects undefined zero phases.
Wave 9 uses `wave9_unitary` with scaled input and a different phase rule.
Check `ags-graph audit adapters --against QCAT_HOLO` for exact source
matches. Replay the historical drivers for their original results.

## Offline preflight for new drivers

For blind scoring use [grouping and heldout](experiments/blind.py) after
freezing predictions. Supply a complete partition, the item-to-class key,
and ordered (case ID, value) streams for truth and every arm. Declare the
training IDs separately. Exact wins and losses are paired on the same cases.
For continuous predictions inspect maximum absolute error against the
preregistered threshold. The caller is responsible for a complete training
list, forecast chronology and keeping the hidden labels from the learner.
Run `ags-graph audit blind` for the two [recorded examples](../_tools/blind_replay.py).

When actions share a release or library, use `grouped_heldout` with ordered
(case ID, source group) assignments for training and evaluation. Freeze the
comparators and groups before seeing labels. Default `unit="group"` rejects
any shared training group. For new actions on calibrated releases choose
`unit="case"` and report the overlap. Report all control ties, per-group
wins and losses and paired errors. A group label alone cannot establish
independence. Compass 103 holds out actions within calibrated releases.

For [registered studies](../_tools/RESEARCH_GATE.md), [paired](experiments/paired.py)
builds evidence and checks costs, controls and uncertainty for each holdout.
The research gate and the decision graph use the same comparison function.

For a new Compass chain use [verify_pair](verification/formalgen.py)
with two ordered (receipt suffix, mechanism filename) bindings. Keep
the study's kernel, bridge, replay, seal and byte encoder. The runner checks
both receipts, the parent hash and one certified chain without a write mode.
Use `ags-graph audit adapters --against CAT_CAS/active/birth_of_a_compass`
to locate matching drivers. A saved custody check alone does not run Lean.

Use [preflight](verification/preflight.py) to check a complete named
checklist, canonical JSON digests and ordered TSV blocks. Supply the
expected checks separately from the report. A missing check, unexpected
row or non-boolean pass flag stops review. Each experiment keeps its
own live safety and authorization checks.

The [D07 replay](../_tools/d07_replay.py) is a worked example for 17
packages. Run `python -B -m _tools.lab run d07-preflight`. The original
4,096 rows use eight-row blocks. The segmented 10,240 rows use four-row
blocks. Both sample 256 pairs per row, giving 256 and 640 visits per
line respectively. The audit checks both saved coverage digests. It
checks the original run's 32 recorded preflight decisions once. The
generated variants inherit the segmented schedule only.

The old receipt binds CRLF bytes for the grammar and implementation
manifest. The [input list](../_tools/d07_replay_pins.json) pins today's
LF files independently. Only this receipt uses in-memory CRLF reconstruction.
Neither a matching receipt nor a schedule grants live authority.

## Transform and covariance conventions

Use [geometry](numerics/geometry.py) for Q17-style six-feature samples
and the sample covariance spectrum shared by Q20, Q50 and the model tests.
Pass independent Python and CPU Torch generators to `gen_transforms` to
keep another study's random streams intact. `get_eigenspectrum` returns
descending values floored at 1e-10. Use an unfloored estimator for rank.
Run `python -B -m _tools.lab run geometry` for parity against 13 pinned
functions on synthetic inputs. The command never trains a model.

## Recording and replaying experiments

For file equality alone use `_lib.evidence.files.sha256_file(path, expected=pin)`.
It streams a regular file, rejects redirects and checks identity, size and timestamps
across the read. Use `local_path` first for a relative input under a trusted root.
Use `_lib.experiments.inputs` when the computation must consume the exact bytes checked.
The witness checker hashes each cartridge before and after its independent full audit.

Start with the [Lab templates](../_tools/templates/README.md) for new work.
Preview a package with `python -B -m _tools.lab scaffold measurement CAT_CAS/active/example_study`.
Use [outputs.record](experiments/outputs.py) in new modules. The older
package entry point is sealed by Compass and stays byte-identical.
The [entry point](experiments/starter.py) compares by default. Explicit first
capture protects committed paths even when their files are absent. Use
`ags-graph audit outputs` for older drivers that still write in place.

For a historical HFS5 generation use [snapshot](verification/holo_history.py)
with a pinned file and one generation number or full commit ID. It audits
the head and selected generation, closes both mounts and rechecks the file.
Run `python -B -m _tools.lab run holo-history` for three fixed checkpoints
each in Retrace, Reopen and Resound. This only checks container integrity.

For HFS4 and HFS5 run
`python -B -m _tools.lab run native-holo --build-dir "$TMPDIR"` with a
managed disk-backed Scratch directory. The [native audit](verification/holo.py)
checks pinned bytes before and after the read-only full audit. It compiles
the CatOS v4 plugin in a fresh subdirectory. `ags-graph audit holo --json`
marks matching files with `native_target` when the reader pins also match.
That marker is a route to verification. It makes no claim about a run or
the scientific contents.

New Compass drivers can use [scratch_parent and expected_tape_sha](runtime/guest.py).
Set `AGS_LAB_SCRATCH` to the existing managed disk allocation. The helper
rejects symlinks, repository paths and unknown backing devices. It creates
nothing. The tape check supports the 1,024-word generator in Waves 26D–35.
Wave 36 uses another generator. Run `python -B -m _tools.lab run compass-tapes`
to compare 29 expected digests with pinned reports. See `ags-graph audit tapes`
for the pairs. This checks recorded fields only and never boots a guest.

The [guest harness](experiments/guest.py) checks saved C-Wall observer
builds. Use `read_only_bytes` for the recorded ELF segments and pass the
serial text returned by `check_boot` to the study's own parser. Use
`replay` with the registered seed sequence and layout to check a group.
`python -B -m _tools.lab run guests` checks pinned driver, launcher, source
and capture bytes offline. `ags-graph audit guests` links drivers to the
launcher and captures. Neither step rebuilds guests or verifies research
conclusions. Keep the individual parsers, cost bounds and controls.

For Compass and Primon use [accounting](experiments/accounting.py).
Pass a monotonic start to `usage` for wall seconds, cumulative CPU seconds and
the larger Linux peak RSS in MiB across self and waited-for children.
Call `receipt(root, "gate.json", result)` to check sorted compact JSON with
a final newline. Only explicit `score` or `record` can create a new file.
Keep live costs separate and replay against the saved cost record.

For byte-exact output use [measurements.record](experiments/measurements.py)
with a trusted root, a relative JSON name, a value and `style="observer"`
(indented) or `style="picard"` (compact). It preserves key order and checks
by default. Only `check=False` creates a new file, exclusively.
`python -B -m _tools.lab run measurements` checks driver and output hashes
and round-trips the saved bytes. It never reruns the experiment.
`ags-graph audit measurements` lists the indexed links and drift.

Use the same [measurement record](experiments/measurements.py) with
`style="bank"` for sorted compact JSON or `style="cadence"` for sorted
indented JSON. Include the extension. For pre-encoded HOLO and JSONL use
`style="raw"` and supply independently generated bytes. JSONL rows are
validated without reformatting. Keep the lane's cartridge, input pin and
parent checks. Byte comparison alone cannot establish those properties.
The returned digest covers the exact saved bytes. Use `ags-graph audit adapters`
to find matching writers before building a new one.

For new measurements import `record`, `inputs` and `compare_blocks` from
[_lib.experiments](experiments/__init__.py). The original
[experiment_json](experiment_json.py) imports still work.
`record(path, value)` checks the existing JSON. Only the first capture uses
`record(path, value, check=False)`. It creates a new file exclusively in the
Picard compact format. Use string keys and finite numbers. The comparison
ignores object order and distinguishes `true`, `1` and `1.0`. It does not
replace a byte-level checksum. Keep the original scripts for sealed studies.

`inputs(root, pins)` checks a nonempty mapping of relative paths to SHA-256
digests before use. Pass the exact recorded blocks and a matching mapping of
zero-argument readers to `compare_blocks(label, blocks, readers)`. Every block
must match. Keep timing metadata separate when designing new records.
Never use a historical writer as a reader.

For standalone Lean proofs use [verification](verification/__init__.py)
with the pinned binary from [lean_replay](lean_replay.py). Call
`reports(binary, source_bytes, expected=count)` to collect the full ordered
reports after checking every dependency with FormalGen. For an already
pinned historical receipt, `check_record` checks its fields and
`historical_lines` compares its stored first lines against live output.
Keep full reports for new work. See the [replay commands](../_refactor/REPLAY_GUIDE.md#shared-proof-checks).

Use [Lean declarations](verification/lean_names.py) on stripped source to
find qualified theorem names and line numbers. `ags-graph audit theorems`
checks the full declaration set against the pinned QCAT and CatOS catalogue
before showing a match. Proof, axiom and compiler checks remain separate.

For new FormalGen drivers use [kernel and issue](verification/formalgen.py).
Use `exact_checks(measured, expected)` to construct ordered, zero-tolerance
tests before certification. Pass matching keys. Select the preregistered
measurements explicitly if a report also contains exploratory observations.
The caller still has to evaluate all tests and verify the proof and receipt.
`kernel` requires a live kernel verdict bound to the submitted source.
Pass the original lock when checking a repair. `issue` takes a pinned
mechanism file and record digest, an ordered mapping of test names to
exact (actual, predicted) pairs, unsigned evidence and an optional prior
receipt hash. [Replay study 253](../_tools/formalgen_replay.py) with
`python -B -m _tools.lab run formalgen-pair`. It reconstructs two entire
receipts from recorded values without rerunning the measurements.
`ags-graph audit adapters` finds matching historical wrappers. Keep each
original driver and its separate version, lock and chain checks intact.

For a new pinned standalone source use [proof.verify](verification/proof.py).
Pass a root, source name, SHA-256, JSON name and expected declaration count.
The default checks the full saved names and axiom lists. Use `check=False`
only for the first capture at a fresh path.

For proofs with locked statements, pass the source SHA-256, skeleton hash, slot
count, ordered declaration names and independent replacement triples to
[locked.verify](verification/locked.py). Use 1 for the first match or -1 for
all matches. Each mutation must violate the lock. Run `python -B -m _tools.lab
run locked` for the [Climb example](../_tools/locked_proofs.py). Find existing
consumers with `ags-graph audit locks --against CAT_CAS`. Keep study-specific
checks and receipts alongside the original studies.

## Compass experiment files

For new one_digit style drivers use [Files](experiments/compass.py) with the
experiment directory as the root. `lock`, `load`, `pins` and `verify` check
committed inputs against the same Git revision throughout a run. Use
`files.save(name, encoded(result), write=mode())` for exact bytes. The CLI
requires one of `--check` or `--write`. Writes create new files exclusively.

Run `python -B -m _tools.lab run compass-files` to compare ten originals.

For calibrated memory use [Memory](evidence/compass.py). Call `take(name, pin)`
with an independent SHA-256. `seal(name, data)` compares an existing record.
Only `write=True` creates a new file, exclusively. For other Compass producers,
`open_record(raw, pin, kind)` verifies the external digest, the schema and the
exact two-pass loan and restoration. Run `python -B -m _tools.lab run compass-records`
for nine byte comparisons. These do not repeat the original measurements.
Nine use sorted string keys. The verify227 counter needs integer label order,
which the companion recovers from the recorded events. Keep historical drivers
and their frozen dependencies intact.

## Figures and Eigen Buddy

[Figure](figures.py) draws on a 2× RGB canvas using the Compass DejaVu font
and palette. `Figure.record(path)` compares PNG bytes. The
[Hidden Euler replay](../_tools/figure_replay.py) checks a complete archived
panel against pinned inputs. Pillow and the DejaVu font files affect the bytes.

[Eigen Buddy inference](eigen_inference.py) shares the scalar V3 scorer,
walk register and 14-feature ordering. Supply the lane's own `flux` callback.
The standalone C-Wall harness forbids importing this library in candidates.
Keep its existing rules and use [the parity check](../_tools/eigen_parity.py)
when comparing implementations.

## Compass, NEO and Eigen numerics

For Eigen Buddy layer outputs, use
[`with residual_adapters([(layer, adapter)])`](numerics/adapters.py).
The default adds `0.1 * adapter(hidden)`, preserves singleton tuples and
their auxiliary fields, and removes only the handles it installed. Use a
private model and an out-of-place adapter. Projection hooks have different
semantics. Keep the original hook for replaying sealed experiments.

Use [`_lib.numerics`](numerics/__init__.py) in new code. The shared routines
load NumPy and PyTorch only when called. Keep historical drivers in place.

| Function | Convention |
|---|---|
| `sample_q16(n, dim, rng, device, scale=4.0)` | Real Gaussian samples from the caller's NumPy generator, float64 on CPU, ties to even on the 1/65536 grid, then device transfer. Complex samplers use different streams. |
| `weights_bytes_and_sha256(model)` | Save the ordered PyTorch state dictionary once and hash those bytes. This identifies the serialization. It cannot establish cross-version model equality. |
| `gf2_rank(matrix)`, `gf2_det(matrix)` | Dense integer input reduced mod 2. Use square matrices for determinants. Use the packed and sparse APIs below for other layouts. |
| `det_bitsliced(rows)` | A square grid of int64 vectors. Each bit position holds an independent binary matrix. The output retains the input device and the inputs are untouched. |
| `timing_summary_ms(samples)` | Wave 75 median, upper minus lower indexed quartile and minimum in milliseconds, rounded to three decimals. Supply the measured samples and keep the original clock and warmup policy. |

For a handoff, use [model_state.require_same_state](numerics/model_state.py)
on two quiescent dense CPU modules. `differences` reports every changed
registration and the first differing element of each comparable tensor.
It includes tied parameter names and persistent and transient buffers.
It checks logical tensor bytes, leaving storage layout, custom state,
forward behavior and repair necessity to separate tests. Preserve the
[original context](../CAT_CAS/active/birth_of_a_compass/knowability_reports/recast.md)
and test the final patch again. See the
[one-buffer witness](../CAT_CAS/active/birth_of_a_compass/knowability_reports/faultline.md).
`ags-graph audit state --against EIGEN_HOLO` finds candidate callers.

From the Lab run `python -B -m _tools.lab run numerics`. The
[CPU comparison](../_tools/numeric_replay.py) reads
[31 pinned files](../_tools/numeric_sources.sha256), including the imported
scale, without importing the historical drivers. It checks 15 real samplers,
four serializers on a synthetic model, ten dense rank and determinant helpers,
and a timing summary with a synthetic clock. Four packed helpers run on CPU
with only the allocation redirected. Four Triton popcount definitions receive
a syntax comparison only. This check makes no GPU or throughput claim.

## Comparing behavior across interventions and restarts

Keep the exact registered-state check. Add an ordered [behavioral panel](numerics/behavior.py)
when a change can affect answers. Each row supplies a unique case name, the complete
input and the observed output as finite JSON values. Include the task, decoding
settings and relevant context in the input. Choose the cases before comparison.

```python
from _lib.numerics.behavior import capture, intervention, require_restart

reference = capture(expected_rows)
before = capture(baseline_rows)
after = capture(intervention_rows)
effects = intervention(reference, before, after, sham=capture(control_rows))
pin = after.digest()  # Save with the originating run.
require_restart(pin, independently_observed_rows)
```

The control must match the baseline. Without a control the comparison is descriptive.
A restart check requires independently observed rows and a trusted earlier digest.
Matching sampled outputs says nothing about unobserved inputs or work saved.
Use `ags-graph audit behavior` to see why the same edit can help one case and hurt another.

## Binary and prime-field rank

All three binary inputs use the same [GF(2) elimination](modular_rank.py).
The packed and sparse routes work with Python alone. Dense rank uses NumPy.

```python
from _lib.modular_rank import gf2_rank_bits, gf2_rank_indices, rank_mod

assert gf2_rank_bits([0b011, 0b110, 0b101]) == 2
assert gf2_rank_indices(3, [(0, 1), (1, 2), (0, 2)]) == 2
rows = [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
assert rank_mod(rows, 2) == 2
assert rank_mod(rows, 3) == 3
```

Bit zero is column zero. Packed rows are nonnegative integers of arbitrary
width. Sparse indices contribute once per occurrence, so two occurrences
cancel. If an edge represents set membership, deduplicate its vertices first.
Dense integers are reduced modulo the prime. A rank drop at one prime does
not establish a rank drop over the rationals.

## Joint counts for XOR-shared seeds

Use [xor_joint_counts](invariants.py) on binary integer arrays with axes
`(population, world, event, seed)`. Supply two events and a power-of-two
number of seeds. At shift `d`, compare the first event at `i` with the
second at `i ^ d` in the same world. The first return value contains
signed integer counts in order `neither, first only, second only, both`.
The second gives the Walsh spectrum of the joint hits by population.
See the [shift and arithmetic controls](../_refactor/CONNECTIONS.md#xor-shift-controls)
before substituting another transform.

## Spectral concentration

Pass **eigenvalues** to [participation_ratio](spectral.py). Square singular
values and apply the source's covariance normalization first. An absolute
cutoff depends on that normalization. The helper retains finite positive
values strictly above both floors and returns NaN if none survive.

| Reference | Input convention | Selection |
|---|---|---|
| [HOLO text](../EIGEN_HOLO/holo/compression/image/vector_quant/manifold_text.py) | Centered sample covariance | `atol=1e-10` |
| [QGT](qgt_lib/python/qgt.py) | Embeddings, row normalization on by default | `atol=1e-10`. QGT returns zero for an empty spectrum |
| [FORMULA Q07](../FORMULA/active/v2_3/q07_multiscale/scripts/run_q07_multiscale.py) | Symmetrized matrix | `rtol=1e-12`. Q07 rejects a nonpositive maximum |

For the number of modes retaining a target variance use
`effective_rank_at_threshold`. [Eigen Buddy training](../EIGEN_HOLO/eigen_buddy/training/thermo.py)
tracks phase diversity via the Kuramoto order parameter. Its similarly named
metric measures a different quantity.

## Bootstrap intervals

```python
from statistics import median
from _lib.stats import bootstrap_ci

sample = [1, 2, 4, 8, 100]
mean_bounds = bootstrap_ci(sample, n_boot=2000, alpha=0.05, seed=42)
median_bounds = bootstrap_ci(sample, n_boot=2000, alpha=0.05, seed=42, statistic=median)
```

[bootstrap_ci](stats.py) resamples one finite numeric sample and returns
`(low, high)` with linear percentile interpolation. Convert Boolean trials
to 0 and 1 explicitly. For paired mean differences, preserve pairs when
filtering and resample their differences. Independent groups need a separate
resampling design. Record the statistic, sample unit, seed, draw count and
alpha. A NumPy generator and Python's local random stream differ even with
the same seed.

## Checks · 2026-12-13

Run `python -B -m pytest -q -p no:cacheprovider _lib/tests/test_shared_math.py`
in the Lab environment. The [tests](tests/test_shared_math.py) enumerate
all 512 binary 3×3 matrices and check scale invariance and seeded intervals.

The migration comparison used the arithmetic functions at `63b78d75`
with 150 seeded cases per reference. It checked the [N15](../CAT_CAS/baselines/b09_catalytic_register_records/n_stages/n15_wall2_twotape_phase_transitions/wall2_sim.py)
and [N33](../CAT_CAS/baselines/b09_catalytic_register_records/n_stages/n33_bpspace_sketch_and_gfp_crt_wall2/verify_n33_bpspace_sketch_and_gfp_crt.py)
packed solvers, [E1](../CAT_CAS/active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E1_bare_cycle.py)
on distinct edge endpoints, the three spectral references above with QGT
normalization disabled, and the prior shared defaults. The comparison ran
isolated arithmetic on synthetic inputs. The historical experiments retain
their original results.
