# Buddy-Only CAT_CHAT Integration Loop (`INTEGRATION QUALIFICATION`)

Assembles the full **Write -> Read -> Revise/Choose -> Return -> Learn/Restart**
loop from existing, unmodified peer components via read-only import — **no Qwen yet**:

- Brain: `EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v4.EigenBuddyV4` (`c_clean = 0`, `unitary_mode = "analytic_2x2"`, `Q16` `int64` exact inverse) + `SpeculativeTapeSession` (`with tape.branch()`).
- Storage & Vault: `EIGEN_HOLO.holo.container.HoloDriveV5` (`HFS5`) + `catos/v4/python/holo_drive_v5_bridge.CatOSHoloV5Vault` (`cold_mount_into`, `borrow_tensor`, `try_promote`).
- **Scope label:** **`INTEGRATION QUALIFICATION`** (wiring & invariance proof on a procedural failed-build diagnosis task; **NOT** a reasoning-superiority claim — the compact ordinary solver solves 100% by design and is reported alongside).

## Qualification results (`results.json`, 3 seeds: `7801..7803`, pure CPU)

All 8 frozen criteria passed (`all_criteria_passed: true`, `247.49s` total, `5/5` unit tests in `0.86s`):

| Model / Solver | Params (ratio) | Probe Acc | Action Acc | `8x` OOD Restore Err | SHA-256 Restore | `Joint_all` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`EigenBuddyV4` (`c_clean=0`, HFS5-mounted)** | `5,567` (`1.00x`) | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | **`0.0`** | **`1.0000`** | **`1.0000 ± 0.0000`** |
| `Irreversible GRU` (`lam_restore=10.0`) | `5,655` (`1.016x`) | `0.3542 ± 0.0874` | `0.2630 ± 0.0215` | `4.83–5.25` (ID) | `0.0000` | `0.0000` |
| `Irreversible MLP` (`lam_restore=10.0`) | `5,495` (`1.013x`) | `0.3438 ± 0.0179` | `0.2279 ± 0.0341` | `3.05–3.93` (ID) | `0.0000` | `0.0000` |
| Compact ordinary solver | — | `1.0000` | `1.0000` | n/a | n/a | `1.0000` (tie expected) |

Causal checks on matched counterfactual pairs (identical `p*` & exact same late observation, opposite targets):
`cut` drop `-0.7474 ± 0.0163`, `corrupt` drop `-0.3568 ± 0.0193`, bidirectional `twin` swap flip `1.0000 ± 0.0000`, `unrelated` donor hit `0.2396 ± 0.0045` (`+76.04 pp` specificity), `rescue` agreement `1.0000 ± 0.0000`.
Kill control (`skip_uncompute`): `restore_err = 38.12`, `sha256_match = false`; HFS5 `borrow_tensor()` raised `HoloIntegrityError` on skip-uncompute.
`try_promote()`: poisoned restore (`1e-3`) and validation regression (`0.50`) both rejected fail-closed preserving gen `2`; learned gen `3` promoted (`58,624` B appended) and fresh subprocess cold-mounted gen `3` (`21/21` 4K-aligned zero-copy read-only views, matching `super_root_sha256`, `4/4` episodes restored `0.0`).

*Key implementation notes & limits:*
- `auto_trans_scale=False` is required so chunked `with tape.branch(x_brief): with tape.branch(x_obs):` matches flat `catalytic_2pass(cat([x_brief, x_obs]))` bit-for-bit.
- Dirty tapes lie on the **`Q16` fixed-point lattice** (`np.round(raw * 65536) / 65536`); raw continuous float64 uniform(`-32, 32`) introduces a 1-ULP (`7.105e-15`) residue on add/sub of Q16 translations.
- `lam_restore = 10.0` swamped task gradients for the irreversible GRU/MLP baselines; this result does NOT claim irreversible nets fail the task without the restoration constraint.

## Clean-byte budget accounting (single episode, `d_half = 16`, `d_total = 32`)

| Component | Bytes | Role |
| :--- | ---: | :--- |
| Clean recurrent scalars (`c_clean = 0`) | `0` | Zero clean hidden state crosses steps |
| Borrowed dirty tape (`w_live`, `float64` Q16) | `256` | Occupied borrowed workspace, restored bit-exact `0.0` |
| Shadow rail (`w_shadow`, `float64` Q16) | `256` | 2-pass BCKLS cancellation reference (explicitly charged) |
| Read-only input stream (`6 x 12 float64`) | `576` | Re-read in reverse for algebraic uncomputation |
| `verify_sha` digest | `32` | Independent SHA-256 return check |
| Owned HFS5 container (seed 0 gen 1) | `64,960` | Intentional learning (`try_promote`), accounted separately |

## Neo3000 `latent_build/` drop-in interface

`task.py` exports the exact pair manifest shape used by
`Neo3000/tools/qwen35-small-probe/latent_build/scorer.py` (`pair_id`, `repo`,
`members[]` with `id`, `expected_action`, `favourite_action`, `cheapest_action`,
`brief_text`, `late_text`, `cue_text`). `run_probe(episode, probe_idx)` executes
mechanically with zero decision rules and zero repair of wrong probe choices.
To swap Qwen in later, replace `run_buddy_episode_live()` with the `latent_build`
native worker adapter consuming `(brief_text, late_text, cue_text)` on real OSS logs
(after G0 text competence passes and an authorized launch contract opens).

## Reproduce (pure CPU, real-disk scratch)

```sh
.venv-linux/bin/python -B -m unittest THOUGHT.LAB.AGENTS.cat_chat.buddy_loop.test_buddy_loop
.venv-linux/bin/python -B -m THOUGHT.LAB.AGENTS.cat_chat.buddy_loop.run_qualification \
  --scratch /path/to/disk/scratch \
  --out THOUGHT/LAB/AGENTS/cat_chat/buddy_loop/results.json
```
