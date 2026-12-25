# Zero-PyTorch NEO3000 Milestones 4–5 (`buddy_consolidate`)

100% pure NumPy + stdlib + `cryptography` (`ZERO_TORCH_OK`, verified in parent and
clean cold-recovery subprocess) built strictly by importing Neon's unmodified
Phase-21 modules (`EigenBuddyRuntimeV5`, `HoloDriveV5`,
`compile_literal_eigenbuddy_weights`, `audit_specialist_blind_two_channel`,
`compute_gate_then_barycenter_cat0`, `score_polynomial_unbiased_walsh_compass`).
**Zero edits** to `EIGEN_HOLO/`, `CAT_CAS/`, `catos/`, `FORMALGEN/`, or `Neo3000/`.

- **Dev families:** `zlib`, `expat`, `bz2` (`128` dev states).
- **Held-out families:** `lzma`, `png` (`128` strictly disjoint held-out states; real GCC/LD/AR/NM + upstream library execution).
- **Multi-factor law:** `maj(x0*x1*x2, x1*x2*x3, x0*x2*x3*x4)`. *(Exact Walsh check revealed hidden 2-body term `-0.5 * x2 * x4`, giving `75%` theoretical 2-body ceiling; `pairwise_2factor_logreg` hit `0.6719` on 128-row dev fit!)*

## Results (`results.json`, 3 seeds `9401..9403`, pure CPU, `12.43s`, `4/4` unit tests)

**Overall honest verdict (frozen thresholds kept untouched):**
- **Milestone 4 (`HOLO` provenance, blind anti-shortcut consolidation, cold recovery):** **`FAIL` (3 specific frozen checks missed)** — core pipeline passed `ZERO_TORCH_OK`, Ed25519 cartridge + both negative controls, `3/3` blind `7/7` rejection of failing peers, `90.62%` vs `43.75%` unfiltered (`bce 0.3038` vs `8.0742` = `26.58x` lower), `0.0` cold-reload logit diff (`50.3 ms`), and `0.0` `Q16` `8x` OOD `borrow_tensor()` restore + kill control; **missed:** (1) `max_decoy_drift = 6.885e-8 > 1e-12` because `EigenBuddyHoloAdapterBankV5` casts `float64 -> float32` on HFS5 save; (2) `pairwise_2factor_logreg = 0.6719 > 0.65` (due to the hidden `-0.5 * x2 * x4` Walsh term); (3) real GCC held-out execution on the first 8 configs matched `gate_then_barycenter`'s `90.62%` accuracy (`6/8 = 0.75 < 1.0`, opposite action exited `42` on all `6/6` matching builds).
- **Milestone 5 (frozen Procrustes J-space transfer, `256 B` cap):** **`PASS`**.

### Consolidation comparison (Milestone 4, held-out 128 states, 3 seeds)

| Strategy | Held-out Acc | Held-out BCE | Note |
| :--- | ---: | ---: | :--- |
| `sequential_merge` (all 7 peers) | `0.4115 ± 0.0316` | `10.8579 ± 0.8438` | Poisoned by failing peers |
| `naive_uniform_merge` (all 7 peers) | `0.4375 ± 0.0206` | `8.0742 ± 0.5743` | Poisoned by failing peers |
| `clean_only_oracle` (4 clean peers) | `0.9062 ± 0.0000` | `0.3038 ± 0.0056` | Oracle reference |
| **`gate_then_barycenter` (blind 2-ch gate)** | **`0.9062 ± 0.0000`** | **`0.3038 ± 0.0056`** | `3/3` exact `7/7` blind flags; `6.88e-8` f32 drift |
| `proportional_gated` (blind 2-ch weighted) | `0.9323 ± 0.0119` | `0.2739 ± 0.0054` | Down-weights weaker clean peers |

Shortcuts (dev-fit -> held-out): `best_1factor (b_2==1) = 0.4453`, `linear_logreg_raw_8bits = 0.3984`, `pairwise_2factor_logreg = 0.6719` (`-0.5 * x2 * x4` gives `0.75` full-table 2-body ceiling), `uncapped_oracle_ceiling_3_4factor = 1.0000`.

### Frozen J-space transfer vs matched `256 B` numeric channel (Milestone 5, 3 seeds)

| Transfer arm (`256 B` = `32 x float64`) | Held-out Acc | Causal interventions (`32` CF pairs/seed) |
| :--- | ---: | :--- |
| **`frozen_jspace_aligned` (Procrustes on dev)** | **`1.0000 ± 0.0000`** | `erase` drop `0.5391`, `swap` flip **`1.0000`**, `restore` **`1.0000`** |
| `unaligned_jspace` | `0.6354 ± 0.1017` | Raw Donor basis mismatches Peer basis |
| `random_orthogonal_acc` | `0.5625 ± 0.0475` | Negative rotation control |
| `no_transfer` (`0 B`) | `0.4609 ± 0.0000` | Peer lacks `(x1, x2)` |
| `direct_numeric_raw_256B` (raw 5 bits, linear) | `0.3828 ± 0.0000` | Cannot linearly express 3/4-factor parity |
| `direct_numeric_features_256B` (same 14 terms, unrotated) | `1.0000 ± 0.0000` | Honest tie (orthogonal alignment preserves info) |

## Resource accounting (`results.json`, seed 0)

| Resource | Cost | Ownership |
| :--- | ---: | :--- |
| Consolidated HFS5 `.holo` container | `6,016 B` | Owned durable state (`super_root_sha256` verified) |
| Ed25519 proof-carrying cartridge | `27,776 B` | Owned policy proof (`lean_executed = false` on host) |
| Consolidated weight vector (`163 x float64`) | `1,304 B` | Owned |
| `dirty_tape` (`32 x float64` Q16 `SL(2)`) | `256 B` | Borrowed catalytic workspace (`0.0` restore, kill caught) |
| Transfer channel message (`32 x float64`) | `256 B` | Per-message cap |
| Cold-process recovery (`ZERO_TORCH_OK`) | `50.314 ms` | `0.0` max logit diff vs pre-save |

## Reproduce (pure CPU, zero PyTorch, real-disk scratch)

```sh
.venv-linux/bin/python -B -m unittest THOUGHT.LAB.AGENTS.cat_chat.buddy_consolidate.test_buddy_consolidate
.venv-linux/bin/python -B -m THOUGHT.LAB.AGENTS.cat_chat.buddy_consolidate.run_m45 \
  --scratch /path/to/disk/scratch \
  --out THOUGHT/LAB/AGENTS/cat_chat/buddy_consolidate/results.json
```
