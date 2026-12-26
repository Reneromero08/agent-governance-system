# CAT_CAS Shared Primitives (`THOUGHT/LAB/CAT_CAS/_lib/`)

Canonical reusable Python, C11, Phase-QEMU, and Lean 4 libraries for `CAT_CAS`.
Local `catalytic_tape.py` and `reversible_cpu.py` files inside Tracks 1-6 and
`b07_decoder_49/` are thin 8-line compatibility shims delegating here (`L1-01`).

## Python Primitives (`_lib/*.py`)
- [native_instructions.py](native_instructions.py) counts restricted x86 mnemonics in GNU objdump output for CatOS v4.2–4.3 and NEO Waves 61–65. A tool failure stops verification.
- `paths.py` -- `repo_root()`, `cat_cas_root()`, `find_exp()`, and `resolve_path()` (reads `control/path_aliases.json`)
- `catalytic_tape.py` -- canonical reversible catalytic tape primitive
- `catalytic_engine.py` -- catalytic engine driver
- `reversible_cpu.py` -- canonical reversible CPU primitive
- `tree_eval.py` -- catalytic tree evaluation helper
- `no_smuggle_gate.py` -- pure-stdlib hardened no-smuggle + random-private-fold gate (`--self-test`, `L1-04`)
- `holo_schema.py` -- strict `.holo` v1.4.0 validator + tamper/smuggle detector (`--self-test`, `L1-08`)
- `evidence_custody.py` -- fail-closed SHA-256 manifest + quorum replay verifier (`--self-test`, `L1-05`)

## Generating paired Compass measurements

The [passive generator](compass_generation.py) checks two pinned template
journals, then draws fresh paired observations for all 96 sensors. It imports
no experiment scripts. For Online Map style worlds, call it from the evaluator
with the stream IDs and seed base registered for each split.

```python
from CAT_CAS._lib.compass_generation import generate
from CAT_CAS._lib.compass_panels import mapped_row
from CAT_CAS._lib.compass_replay import journal

keys = set()
train = generate(train_ids, train_seed, mapped_row, used_keys=keys)
test = generate(test_ids, test_seed, mapped_row, used_keys=keys)
raw = journal(test.rows())
```

Use disjoint windows of 960,000 physical seeds. Stream order sets the draw
positions. Stream IDs determine the public faces and mapped sites. Pass the
same key set to catch accidental reuse. A custom row builder receives
`(stream, sensor, initial, zero, one)` in sensor order. Each panel contains
two complementary vectors of 64 counts. Keep hidden faces and raw counts in
the evaluator. Give a blind learner only its registered paid observations.

Record the stream order, seed base, source and template hashes, journal hash,
`batch.totals` and `batch.digest` (SHA-256 over all 96 restoration receipts).
The [generation check](../tools/check_compass_generation.py) compares eight
historical acquisitions in memory. Run it from `THOUGHT/LAB`.

```sh
python3 -B -m CAT_CAS.tools.check_compass_generation
```

## Replaying Compass measurements

Run from `THOUGHT/LAB` with the Lab Python environment and NumPy.

```sh
python3 -B -m CAT_CAS.tools.replay_partial_trust
python3 -B -m CAT_CAS.tools.replay_online_map
python3 -B -m CAT_CAS.tools.replay_adaptive_memory
python3 -B -m CAT_CAS.tools.replay_rule_recall
python3 -B _refactor/replay_audit.py impact CAT_CAS/_lib/compass_beliefs.py
```

The [Partial Trust replay](../tools/replay_partial_trust.py) checks the
recorded journal at `4bfc93e7`. It recomputes forecasts and scores in
memory, then compares both files byte for byte. The original experiment
retains its registered generator and Lean verification.

The [Online Map replay](../tools/replay_online_map.py) checks the decisions,
redacted observations and report at `13629755`. It hashes all five forecasts
before each purchase round and checks the digest against `blind.json`.
The [Adaptive Memory replay](../tools/replay_adaptive_memory.py) checks
both splits at `94ee5372`. The [Rule Recall replay](../tools/replay_rule_recall.py)
checks all seven forecast methods at `050c51f4`. All four use
[Measurements](compass_measurements.py) to resolve file references and verify
SHA-256 in memory.

The [recall observer](compass_recall.py) takes warmup weights and a retention
table. Prime it with `next(player)`, then use `player.send(rules)` to issue
the forecast and `player.send((site, bit))` to reveal one paid answer. Keep
the [schedule and hidden faces](compass_recall_panels.py) with the evaluator.
To check the generation and restoration of only those panels, run
`python3 -B -m CAT_CAS.tools.check_compass_generation rule_recall`.

## Independently checking active questions

Run `python3 -B -m CAT_CAS.tools.audit_compass_queries` from `THOUGHT/LAB`.
Pass `challenge_memory` or `timing_inquiry` to select one frozen experiment.

The [query verifier](compass_query_audit.py) independently reconstructs the
96 signed translations, the active and dormant states and the candidates
compatible with the last five purchases. It chooses the next question for
every reader before applying any answers. Readers share immutable state
only while their purchase histories agree.

The [driver](../tools/audit_compass_queries.py) checks the action and forecast
hashes before opening the raw panels. The [scoring pass](compass_query_scores.py)
checks each purchased bit against its hidden world and recomputes losses,
events and decision criteria. Keep these modules independent of the live
predictor when adding policies. The recorded dependency lists, test commands
and scope of each audit are in the [graph guide](../../_refactor/GRAPH.md#active-question-audits).

## Recording Compass inputs

For a single journal, call `report, raw = inputs.journal(home, report_sha)`
on a new `Measurements()` instance. Use a Lab-relative experiment directory
and a trusted report digest. For split experiments, open the report with
`inputs.record(path, digest)`, follow its linked records with
`inputs.record(path)` and use `inputs.read(path)` for the paid journal.
Commit the forecasts before calling `inputs.verify()` or opening the raw
journal. `inputs.paired_rows(home, split, order, worlds)` checks row order
and reconstructs every paid answer. Run `inputs.verify()` again after scoring.

Record explicit file paths relative to the experiment in `hashes` or
`sources`. Use `../sibling/name.py` for a sibling source. The
[staged check](../../_refactor/GRAPH.md#checking-a-freeze) uses the same
path rules. Avoid modifying shared modules pinned by an existing tape.

For new experiments, import [compass_beliefs](compass_beliefs.py) and
[compass_replay](compass_replay.py) by package name. The following example
shows a single forecast after warmup. Freeze every arm's predictions before
revealing the first paid observation.

```python
from CAT_CAS._lib.compass_beliefs import initialize, reference, vote
from CAT_CAS._lib.compass_replay import buyer, public_rules

ref = reference(warm)
weights = initialize("partial", warm)
rules = public_rules(row["zero"], row["public"])
decision = rules.forecast("partial", weights, ref)
answer = vote(buyer(row["zero"], truth)(site))
weights = rules.update(decision.weights, site, answer, mode="partial", ref=ref)
```

During warmup use `BASE` followed by `rules.update(weights, site, answer)`.
The forecaster uses exact integer weights. The evaluator owns the truth,
purchase budget and timing. Each buyer permits a single valid site.

Use `source_hashes(home, names, inherit=(parent, parent_hashes))` when
extending a sibling's verified input list. On replay, anchor an
`Evidence(home)` instance with `read(name, expected_sha256)`, check its
source maps with `sources(hashes)`, and call `verify()` again after scoring.
The hash checks read historical files without importing their generators.
Keep each new implementation's own source hashes in its own records.

## Verifying new Compass proofs

For one standalone Lean file, use the shared [proof checker](compass_verification.py)
instead of copying a historical verifier. From the Lab, pass the source relative
to `CAT_CAS/active/birth_of_a_compass` and the exact predeclared theorem set.

```sh
python3 -B -m CAT_CAS.tools.audit_compass_proofs --source radical_readout/Radical.lean \
  --theorem Radical.rows_valid --theorem Radical.four_counts --theorem Radical.five_counts \
  --theorem Radical.twins --theorem Radical.repair_count --theorem Radical.obstruction
```

This prints the live kernel result, version, hashes and checked axiom reports
without writing a receipt. In Python call `CAT_CAS._lib.compass_verification.proof(path, names)`.
For historical replay use the case name alone so the pinned receipt controls the check.

### Two-mechanism experiments

Use [compass_pairs](compass_pairs.py) for new Compass verification. It applies
the pinned Lean version, theorem dependency checks and exact rational bridge
from [compass_verification](compass_verification.py). The shared
[FormalGen driver](../../FORMALGEN/formalgen/paired.py) binds each receipt to
its mechanism ID and filename, checks the upstream hash and requires exactly
two valid receipts and one certified chain. Leave archived verifier imports intact.

Put `THOUGHT/LAB` on the Python import path. Keep the experiment's replay,
metric targets, evidence sealing and byte encoding in its own module.
Use `checks(measured, expected)` inside the seal for zero-tolerance tests.

```python
from CAT_CAS._lib.compass_pairs import checks, verify_pair

audit = verify_pair(
    source=HERE / "Example.lean", theorems=THEOREMS, files=FILES,
    proof_ids=PROOF_IDS, names=NAMES, replay=replay, seal=seal, encode=encode,
)
```

Declare all fully qualified theorems printed by Lean. Order the two local
mechanism paths, reused proof IDs and evidence names by chain position.
`seal(replay_result, mechanisms, direct_proof, bridge)` returns two receipts.
By default each `encode(receipt)` must exactly match the bytes of
`evidence_<name>.json`. Use letters, digits, underscores or hyphens in names.
Use `write=True` only for first publication in a directory tree with no
`evidence_*.json` files. To check a frozen pair from the Lab root, run
`python3 -B _refactor/paired_replay.py --replay online_map` with Lean 4.35.0.

## C11 Timing, Custody, Lock-In & SHA-256 (`_lib/c/`, Passes `L1-03` & Pass 2)
- `c/timing/rdtsc.h` -- x86_64 `cpuid+rdtsc`/`rdtscp+cpuid`/`clflush` (`clflush_checked()` + `CLOCK_MONOTONIC` fallback), `fnv1a_64()`, `lcg_next()`
- `c/timing/run_config.h` -- unified `run_config_t`, `worker_mode_t`, optional `stress_policy_t`, `run_config_init_defaults()`
- `c/timing/custody.h` -- verified `pin_to_core()`, `aligned_alloc_touched()`, `aligned_alloc_mlock_ex()`, `custody_verify_buffer()`
- `c/timing/lockin.h` -- Hann-windowed quadrature lock-in demodulator (`lockin_demod()` with DC mean-removal + `lockin_demod_ex()`)
- `c/timing/workers.h` + `c/timing/workers.c` -- shared `worker_state_t`, `worker_start()`, `worker_stop_all()`, `worker_join_all()`
- `c/timing/test_timing.c` + `Makefile` -- `make test` compiles & links `workers.c` with `-std=c11 -Wall -Wextra -Werror -O2 -pthread`
- `c/sha256/sha256.h` + `test_sha256.c` + `Makefile` -- FIPS 180-4 SHA-256 verified against NIST KAT vectors (`SHA256_KAT_TESTS_PASS`)

## Unified Dual-Lane Lock-In Harness (`_lib/audio/`, Pass `L1-07`)
- `dual_lane.c` + `Makefile` -- parameterized C11 harness consolidating the 12-control dual-lane modes (`no_sender`, `public`, `same_candidate`, `dummy`, `lane_swap`, `off_tone`, `hidden_positive`) with headless `--self-test`

## Phase-QEMU Common Contract (`_lib/qemu/`, Pass `L1-06`)
- `phase_tape_common.h` -- frozen V11/V12/V13 PCI register offsets (`0x000..0x280`), anti-substitution invariants, and fail-closed lifecycle state machine (`IDLE -> PREPARED -> DISPATCHED -> RETURNED -> SPENT`, reset/migration -> `SHAM`)
- `modes.json` -- machine-readable registry of `phase_qemu_v0..v14` roles and claim ceilings
- `test_phase_tape.c` + `Makefile` -- `make test` verifies register offsets and fail-closed transitions

## Zero-Mathlib Lean 4 Shared Package (`_lib/lean/`, Pass `L1-02`)
- `lean-toolchain` (`leanprover/lean4:v4.35.0`) + `lakefile.toml` + `CatCasLib.lean`
- `CommRing.lean`, `Ring.lean`, `Mat.lean`, `AxiomAudit.template.lean`
- `audit_generator.py` -- deterministic per-stage `AxiomAudit.lean` generator (`--self-test`)
