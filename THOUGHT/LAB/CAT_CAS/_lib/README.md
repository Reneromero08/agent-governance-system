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

## C11 Timing, Custody & Lock-In (`_lib/c/timing/`, Pass `L1-03`)
- `rdtsc.h` -- x86_64 `cpuid+rdtsc`/`rdtscp+cpuid`/`clflush` (with `CLOCK_MONOTONIC` fallback), `fnv1a_64()`, `lcg_next()`
- `run_config.h` -- unified `run_config_t`, `worker_mode_t`, optional `stress_policy_t`, `run_config_init_defaults()`
- `custody.h` -- `pin_to_core()`, `aligned_alloc_touched()`, `aligned_alloc_mlock()`, `custody_verify_buffer()`
- `lockin.h` -- Hann-windowed quadrature lock-in demodulator (`lockin_demod()`)
- `workers.h` -- shared `worker_state_t` and buffer-sizing constants
- `test_timing.c` + `Makefile` -- `make test` compiles with `-std=c11 -Wall -Wextra -Werror -O2` and verifies all primitives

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
