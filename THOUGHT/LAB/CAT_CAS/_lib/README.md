# CAT_CAS Shared Primitives (`THOUGHT/LAB/CAT_CAS/_lib/`)

Canonical reusable Python, C11, Phase-QEMU, and Lean 4 libraries for `CAT_CAS`.
Local `catalytic_tape.py` and `reversible_cpu.py` files inside Tracks 1-6 and
`b07_decoder_49/` are thin 8-line compatibility shims delegating here (`L1-01`).

## Python Primitives (`_lib/*.py`)
- `paths.py` -- `repo_root()`, `cat_cas_root()`, `find_exp()`, and `resolve_path()` (reads `control/path_aliases.json`)
- `catalytic_tape.py` -- canonical reversible catalytic tape primitive
- `catalytic_engine.py` -- catalytic engine driver
- `reversible_cpu.py` -- canonical reversible CPU primitive
- `tree_eval.py` -- catalytic tree evaluation helper
- `no_smuggle_gate.py` -- pure-stdlib hardened no-smuggle + random-private-fold gate (`--self-test`, `L1-04`)
- `holo_schema.py` -- strict `.holo` v1.4.0 validator + tamper/smuggle detector (`--self-test`, `L1-08`)
- `evidence_custody.py` -- fail-closed SHA-256 manifest + quorum replay verifier (`--self-test`, `L1-05`)

## Verifying a new two-mechanism Compass experiment

Put `THOUGHT/LAB` on the Python import path. Keep the experiment's replay,
metric targets, evidence sealing and byte encoding in its own module.
Use `checks(measured, expected)` inside the seal for zero-tolerance tests.

```python
from CAT_CAS._lib.compass_verification import checks, verify_pair

audit = verify_pair(
    source=HERE / "Example.lean", theorems=THEOREMS, files=FILES,
    proof_ids=PROOF_IDS, names=NAMES, replay=replay, seal=seal, encode=encode,
)
```

Declare all fully qualified theorems printed by Lean. Order the two local
mechanism paths, reused proof IDs and evidence names by chain position.
`seal(replay_result, mechanisms, direct_proof, bridge)` returns two receipts.
By default each `encode(receipt)` must exactly match the bytes of
`evidence_<name>.json`. Use `write=True` only for first publication.
Existing evidence paths are protected. Keep previously pinned scripts intact.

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
