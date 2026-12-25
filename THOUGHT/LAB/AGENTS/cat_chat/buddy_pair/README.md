# Two-Buddy CAT_CHAT Proof of Concept (Neo3000 Milestones 1–3)

Real-incident, language-model-free proof of concept built on `buddy_loop/`
and unmodified peer modules (`EigenBuddyV4` `c_clean = 0` `Q16` `analytic_2x2`,
`HoloDriveV5`, `CatOSHoloV5Vault`). **No Qwen or other LLM.**

- **Dev families (train only):** `zlib`, `expat`, `bz2`, `brotli` (`56` ordered pairs across `18` real `gcc`/`ld`/`ar`/`nm` builds).
- **Held-out families (unseen in training):** `lzma` (`01_compress_easy.c`, `02_decompress.c` + `liblzma.a`), `png` (`pngtest.c` + `libpng16.a` + `libz.a` 3-input chains) — `44` pairs, `12` real build scenes, `raw_nm = 5,833–28,502 B`, `10` matched counterfactual `(REVISE, STABILITY)` pairs with identical late evidence `is_arch_right`. All `10` 3-input scenes (`png` + `brotli`) matched actual GCC outcomes `60/60`.
- **Cross-family read-only check:** `Neo3000/tools/eigen222/evidence/` (CMake `0089`, `4` faults, protected targets `llama-common-base`, `llama-gguf-split`). Linker-trained Buddies cannot zero-shot CMake flag-cover semantics (honest out-of-domain boundary).
- **Channel cap:** `256` bytes per round (`1 x 32-dim float64` J-space vector).
- **Retained belief:** borrowed `Q16`-lattice dirty tape (`c_clean = 0`, exact `0.0` restore on unseen & `8x` OOD tapes, `100%` SHA-256).
- **Board lane:** `CAT_CHAT lane` (`CATCHAT`), building on Neon's `EigenBuddyV4`/`HFS5`, CatOS's `CatOSHoloV5Vault`, NEO's `OP222`/`OP223` (`NEO-20261224042826`), Compass, and KBQA (`KBQA-20261224105342`).

## Results (`results.json`, 3 seeds `8101..8103`, pure CPU, `20.3s`, `3/3` unit tests)

**Milestones:** `M1_competence = PASS`, `M2_persistence = PASS`, `M3_cooperation_vs_isolated = PASS`.

| System (matched total params ~3.2–3.4K) | Params | Channel | Pair Acc | Sign Acc | Plan Exact | Restore Err | `Joint_pair` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **`paired_buddies` (`c_clean=0`, `8x` OOD)** | `3,292` | `256 B` J-vec | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`0.0`** | **`1.0000`** |
| `single_A_only` (`nm` stats only) | `3,312` | none | `0.8409` | `0.7273` | `1.0000`* | — | — |
| `single_B_only` (packaging only) | `3,308` | none | `0.7500` | `0.8409` | `0.6667` | — | — |
| `disconnected_peers` (`m_A = 0`) | `3,308` | `0 B` | `0.7651` | — | `0.6111` | — | — |
| `plain_raw_forwarding_256B` (first 256 raw `nm` B) | `3,395` | `256 B` raw | `0.8636` | `0.9091` | `0.8333` | — | — |
| `fixed_dispatch` (`keep`/`arch_last`/`reverse`) | `0` | none | `0.7727 / 0.7955 / 0.2273` | `0.5455 / 0.7500 / 0.4545` | `0.5833 / 0.6667 / 0.0000` | — | — |
| `irreversible_pair_gru` (`lam_restore=10.0`) | `3,198` | `256 B` J-vec | `0.4773` | `0.5152` | `0.4444` | `4.82–5.19` | **`0.0000`** |
| `centralized_capped_msg` (m_A + 2 pkg bits) | `3,241` | `256 B` J-vec | `1.0000` | `1.0000` | `1.0000` | n/a | n/a |
| `compact_summary_forwarding_2bit` (honest control) | `0` | `1 B` (2 bits) | `1.0000` | `1.0000` | `1.0000` | n/a | n/a |
| `centralized_uncapped_ceiling` (all raw + magic) | `0` | uncapped | `1.0000` | `1.0000` | `1.0000` | n/a | n/a |

*\*`single_A_only` achieves `plan_exact = 1.0` conservatively by vetoing valid materialized-object orders (`sign_acc = 0.7273`), hurting stability.*

**Honest limits (what this does NOT establish):**
- **2-bit summary forwarding suffices completely:** if Buddy A computes `(l_provides_r, r_provides_l)` and sends 1 byte directly (`<= 256 B`), a 1-line rule hits `1.0000`.
- **Centralized message decoding matches accuracy:** `centralized_capped_msg` (`3,241p`) ties `paired_buddies` at `1.0000`; decentralized Buddy B buys exact `0.0` `Q16` dirty-tape restoration rather than extra accuracy.
- **No complexity-wall or resource-advantage claim:** the uncapped ceiling ties at `1.0000` as expected; `lam_restore = 10.0` swamped task gradients for `irreversible_pair_gru`.
- **Domain scope:** linker-trained Buddies do not generalize zero-shot to CMake flag covers (`OP222`). Real upstream programs (`12` held-out scenes across `2` families) are correlated build variants, not `44` independent production outages.

## Reproduce (pure CPU, real-disk scratch)

```sh
.venv-linux/bin/python -B -m unittest THOUGHT.LAB.AGENTS.cat_chat.buddy_pair.test_buddy_pair
.venv-linux/bin/python -B -m THOUGHT.LAB.AGENTS.cat_chat.buddy_pair.run_poc \
  --scratch /path/to/disk/scratch \
  --out THOUGHT/LAB/AGENTS/cat_chat/buddy_pair/results.json
```
