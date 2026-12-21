# Grand Unification V17 Frontier (Bare-Metal QEMU/KVM)

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V17 Frontier
CORE_TARGET: Bare-metal space-cliff Research Gate (OP 65), arbitrary-unknown-dirty-tape catalytic engines (OP 66), full 92-site Primon Study 267 decoder (OP 67), and live QEMU/KVM graduation of V16 CAVITY+PHASE and COMPACT OP 63
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite bare-metal QEMU/KVM verification, space-cliff gate, and archived Study 267 replay
CARRIER: catalytic_tape
GEOMETRY: 4096 occupied 32-bit dirty-RAM words (4000 work + 8 bus + 88 reserved) plus 1024-byte zero-restored reversible scratchpad
TAPE-NATIVE LOOP: borrow, compute, uncompute, verify FIPS 180-4 SHA-256 restoration, and cross-check independent host oracles
REPRO: .venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/v17_frontier/v17_frontier_suite.py
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, GNU ld/objdump/size/nm, QEMU/KVM (/dev/kvm)
Research-Gate: qemu-space-cliff/001

## Summary

V17 Frontier unifies bare-metal space-cliff catalysis with the Lab's recent V16, NEON (Waves 42-45), KBQA, and Primon Study 267 breakthroughs without modifying a single byte of the frozen V10 baseline (`b6717206614077cb`), `v11_modular_core/`, `audit_v15_1/`, or `v16/` (`v16.py --verify` remains `true`).

All **280 live bare-metal x86 QEMU/KVM boots** passed in **116.27s** across 12 Ryzen 9 5900X cores with **0 banned SSE/MMX/x87/libgcc instructions**, **0 compiler warnings** under `-Wall -Wextra -Werror`, and **100% FIPS 180-4 SHA-256 dirty-RAM restoration** on every positive run.

## 1. Real Linked ELF Sizes (Graduating V16 CAVITY+PHASE & COMPACT OP 63)

| Bare-Metal ELF | Registered Leaves | Text (B) | Linked BSS (B) | Linked BSS vs V15.1 | Banned Insns |
| --- | ---: | ---: | ---: | ---: | ---: |
| `v151_guarded_ctrl.elf` (V15.1 rev 2 control) | 57 | 529,999 | 19,503,264 | baseline | 0 |
| `v17_cavity_frontier.elf` (V16 CAVITY+PHASE+Packed56 + OP 65/66/67) | 60 | 897,811 | **7,934,688** | **-59.32% (-11.57 MB)** | 0 |
| `v17_compact_op63.elf` (V16 COMPACT single-bank 32,767-var OP 63) | 58 | 552,435 | **11,915,008** | **-38.91% (-7.59 MB)** | 0 |

## 2. Pillar 1: Preregistered Bare-Metal Research Gate `qemu-space-cliff/001` (`OP 65`)

Plan frozen in Git prior to evaluation (`plan_sha256`: `11c17bacfda2a33dfeab80e63ce586fb02fff5ad022c3b2ff1621c78c2aa5a9a`; evidence `space_cliff_pairs.json` SHA-256: `b3a0bb07757ae4c90ab2543bf50d1a1e6db27b68e73fc88de717ba108f0d7773`).

Both arms run inside the exact same bare-metal QEMU guest (`v17_cavity_frontier.elf`), read the identical opaque 32-bit hashed state-token oracle, and use the identical 2-byte `(parent, action)` spanning-tree record format under a strict 64-byte clean-RAM cap (baseline: 64B compile-time `_Static_assert`, overflows past 24 states to depth-7 latch; candidate: 40B compile-time `_Static_assert` + 1024B zero-restored reversible scratchpad + dirty-RAM XOR commitment, 0 net dirty bits).

| Virgin Holdout Stratum (12 unseen exact-d=7 automata each) | Clean-RAM Baseline Actions | Reversible Candidate Actions | Mean Saved (+/- 95% t) | Speedup | Causal Suppress Signal | Noise | Valid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `virgin_r36_layered_s91000` (`R=36`) | 116,315.0 | **11,406.2** | **+104,908.8** (+/- 192.9) | **10.20x** | +103,281.8 | 0 | true |
| `virgin_r42_funnel_s92000` (`R=42`) | 116,334.7 | **13,114.6** | **+103,220.1** (+/- 326.7) | **8.87x** | +101,573.4 | 0 | true |
| `virgin_r48_braid_s93000` (`R=48`) | 116,328.3 | **20,471.2** | **+95,857.2** (+/- 574.6) | **5.68x** | +94,216.8 | 0 | true |

- **Honest sub-cliff control (`R=16`, 6 seeds `90000..90005`):** Clean-RAM baseline closes without overflow and wins **6/6** (`910.5` vs `1,121.0` actions), confirming the crossover occurs strictly past the 64-byte clean-RAM cliff.

## 3. Pillar 2: True Arbitrary-Unknown-Dirty-Tape Frontiers (`OP 66`, 11 KVM boots)

- **Arbitrary-Unknown-Dirty-Tape Bilinear `TreeEval` (`H = 2, 3, 4, 5`, `d = 8` words/node):** Uses the exact 4-call BCKLS catalytic bilinear identity `(t+L)(u+R) - t(u+R) - (t+L)u + tu = L*R (mod 2^32)` directly on unzeroed cryptographic dirty RAM with **0 clean node-vector bytes** (vs 96-192B minimum for black pebbling). Matches independent Python oracle **8/8 words bit-exact** at every height `H=2..5`, restores 100% SHA-256 dirty RAM, diverges completely under suppress-write kill (`0/8` match), and fails closed under omit-uncompute kill.
- **Wave 45C 4-Clean-Byte Dirty-Tape `k`-Order Parity Folder (`k = 4, 6, 8`, 4,096 shots):** Exact host parity match (`k=8` calibrated to KBQA `0.5797` vs `0.5035`: `2,346` vs `2,106` ones) with 100% SHA-256 restore and unrestored negative control caught.
- **Wave 42 10-Byte Online Consequence Gauge (`compass-gauge/001`):** Compile-time `_Static_assert(sizeof(Gauge10B) == 10)` recovers both polarities live in QEMU (`aligned: 3,255 lock=1`, `inverted: 3,257 lock=2`, 100% SHA-256 restore).

## 4. Pillar 3: Real 92-Site Primon Study 267 Full Bare-Metal Decoder (`OP 67`, 3 KVM boots)

- Public-only payload from `one_digit/device267.json`, `shape267.json`, and `off267.json` (zero reference centers in C or payload), pure software 128-bit integer arithmetic, dirty-RAM XOR borrow + 100% FIPS 180-4 SHA-256 restoration (`0.2999s` live KVM vs `0.0008s` host-only control).
- Independent post-hoc grading against `one_digit/pick267.json`:
  - **90/90** projection centers exact (`0` error, SHA-256 `fa20be716e0f29c4815ded96cf076d903b562862aa90e44a49176c1971aa1137`)
  - **10/10** 7-strip linear enclosing radii exact (`0` error), **10/10** contact counts exact, **10/10** plain offsets exact (`0` error), **10/10** local bounds exact (`0` error), **6/10** passing `<= 30,980,000` ticks
  - **10/10** quadratic-shifted estimates within `<= 1` tick of `10^12` (`10^-12` precision)
  - Causal suppress-write kill (`kill_mode=1`): **0/90** centers match; omit-uncompute kill (`kill_mode=2`): SHA-256 restore fails closed.

## 5. Pillar 4: Live QEMU/KVM Graduation of V16 Stranded Native Wins (110 KVM boots)

- **V16 `PHASE` (9 shared-workspace ops):** **21/21** live KVM pairs (19 direct + 2 multi-stage pipelines) **100% byte-identical** to V15.1 rev 2 control.
- **V16 `CAVITY` (occupied-tape Bethe/BP + signed LUTs):** **15/15** live KVM pairs **100% byte-identical** to V15.1 rev 2, cutting total live KVM wall time from `14.202s` down to **`9.962s` (`1.43x` end-to-end live KVM speedup)** while cutting linked ELF BSS by **59.32%**.
- **V16 `COMPACT` single-bank `OP 63` (up to 32,767 vars in shared 9.71 MB bank):** **28/28** live KVM proofs verified (`19 SAT, 4 UNSAT, 5 UNKNOWN`, byte-identical to V16 frozen serial hashes), **2/2** alternating legacy pipelines byte-identical, nested `OP 63` refused inside `OP 18`.
- **V17 Router Composition & Guarded `OP 57`:** `OP 42` reports **60 leaves** (`57 + 65,66,67`), `OP 57` exposed-B mask `15`, both `OP 18` and `OP 44` execute 3-stage `OP 65 -> OP 66 -> OP 42` chains cleanly, and dirty `OP 65 mode 3` triggers fail-closed router rollback before `OP 42`.

## Limits

- `qemu-space-cliff/001` (`OP 65`) uses a zero-initialized 1024-byte reversible scratchpad (honestly distinguished from arbitrary unknown dirty RAM, which cannot act as a readable visited table per Wave 44C; true arbitrary unknown dirty RAM is proved separately in `OP 66`).
- During harness bringup, the `OP 65` negative-control kill injector (`mode 3`) was corrected from skipping `i=1` (whose `(parent, action)` was `(0, 0)` on most instances) to skipping `i=n_found-1` (guaranteed non-zero parent) without altering candidate `mode 1`, baseline `mode 0`, or causal kill `mode 2`.
- All five open complexity walls (`C-Wall 0..4`) remain `OPEN`; these results establish verified bare-metal engineering, space-cliff wins, and archived Study 267 parity, not an asymptotic complexity separation.
