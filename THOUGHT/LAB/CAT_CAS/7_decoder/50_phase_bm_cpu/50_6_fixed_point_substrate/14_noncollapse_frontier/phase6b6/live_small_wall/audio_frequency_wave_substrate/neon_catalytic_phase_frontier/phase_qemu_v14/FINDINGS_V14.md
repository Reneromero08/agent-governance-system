# Phase-QEMU V14 Findings: Hardware-Enforced Clean-Space Catalytic Phase PCI Device

**Verdict:** `PASS_COMPILED_PHASE_QEMU_V14_FULL_7_SUITE_M257_AND_M267_ESCAPE`
**QEMU Version:** `10.2.4` (`qemu-system-x86_64`, compiled and linked cleanly)
**PCI Identity:** `1234:11fe` (`phase-qemu-v14`, magic `PH14`, ABI `0x00040000`, `4 MiB` BAR0)
**Restoration Classification:** `EXACT_ALGEBRAIC_RESTORATION` (atomic SHA-256 verification over all 3 hidden resident dirty phase tapes before boundary unlock)
**Verification Level:** `SEPARATE_REFERENCE_PARITY` (headless QTest + real QMP Unix live migration + independent pure-Python NTT, Matrix-Tree, Degree-3 Nonlinear Tree, and Rothaus Bent oracles)

## 1. Architecture Promotion Boundary

Phase-QEMU V14 brings the Stage N1/N2 catalytic phase mechanisms directly into a compiled, guest-visible QEMU 10.2.4 PCI device following the Audio branch's strict promotion law (`V0, V1, V11, V12, V13` preserved unmodified):

- **Hardware-enforced clean register ceiling (`clean-cap = 16` scalar 64-bit words):** Checked atomically by device logic (`REG_CLEAN_REGS_PEAK <= REG_CLEAN_CAP`).
- **Hidden resident dirty catalytic phase tapes (`tau_a, tau_b, tau_c`):** Allocated inside device memory (65,536 words each), seeded once at `CMD_PREPARE` from cryptographic SHA-256 counter-mode entropy, **never mapped to BAR0** and **never serialized into VMState**.
- **Write-only additive output boundary:** `REG_OUTPUT_READS == 0` enforced in hardware; `BAR_OUTPUT_OFFSET` (`0x200000`) and `REG_OUT_SHA0` stay locked (`0xFFFFFFFFFFFFFFFF` / `0xFFFFFFFF`) until atomic SHA-256 verification succeeds, and re-lock immediately on `CMD_ACK_RESPONSE`.
- **Common guest-visible PCI ABI across competing backends:**
  - `0x0e01` (`BACKEND_CATALYTIC_PHASE`): Catalytic Phase-DFT, 4-Corner Catalytic Phase-Convolution, 3-Register Cyclic `pi`-Antipodal Catalytic Matrix TreeEval.
  - `0x0e02` (`BACKEND_CLASSICAL_CLEAN`): Optimal non-catalytic clean-space baselines (Bailey 4-step add-only DFT, Direct convolution, DFS pebbling TreeEval).
  - `0x0e03` (`BACKEND_CLASSICAL_B16`): Generous 30-clean-register Bailey-16 add-only DFT comparator.

## 2. Live Compiled QEMU 10.2.4 QTest Results

### Test 1: Direct BAR0 MMIO Parity & Locked Boundary
- `N = 16, 64, 256` written element-by-element over PCI BAR0 MMIO and read back element-by-element after unlock: **100% bit-for-bit match** against independent Python NTT oracle; boundary locked before execute and re-locked after ACK; `clean_regs = 12 <= 16`; `output_reads = 0`; identical dirty-tape SHA-256 across all 3 generations.

### Test 2: Hardware-Enforced QEMU 10.2.4 DFT Scaling (`N = 16..65536`)
7 generations on ONE resident dirty allocation (`prepare_count = 1`, `reuse_count = 6`, zero resets, empty QEMU stdout/stderr):

| N | Catalytic Ops (`12` regs) | Bailey-1 Ops (`14` regs) | Bailey-16 Ops (`30` regs) | `Gamma` vs Bailey-1 | `Gamma` vs Bailey-16 | Output Parity | Dirty Tape SHA-256 |
|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 16 | 2,524 | 604 | 294 | 0.24x | 0.12x | EXACT | EXACT |
| 64 | 9,336 | 3,888 | 2,330 | 0.42x | 0.25x | EXACT | EXACT |
| 256 | 41,348 | 29,564 | 12,622 | 0.72x | 0.31x | EXACT | EXACT |
| 1,024 | 192,704 | 232,600 | 78,998 | **1.21x** | 0.41x | EXACT | EXACT |
| 4,096 | 895,340 | 1,847,508 | 545,674 | **2.06x** | 0.61x | EXACT | EXACT |
| 16,384 | 4,098,312 | 14,729,552 | 4,019,894 | **3.59x** | 0.98x | EXACT | EXACT |
| **65,536** | **18,482,836** | **117,637,708** | **30,769,426** | **6.36x** | **1.66x** | **EXACT** | **EXACT** |

### Test 3: Hardware-Enforced QEMU 10.2.4 4-Corner Catalytic Convolution (`N = 16..16384`)

| N | Catalytic Conv Ops (`14` regs) | Direct Non-Catalytic Ops | `Gamma` | 3-Tape SHA-256 |
|---:|---:|---:|---:|:---:|
| 16 | 11,646 | 784 | 0.07x | EXACT |
| 64 | 43,164 | 12,352 | 0.29x | EXACT |
| 256 | 190,674 | 196,864 | **1.03x** | EXACT |
| 1,024 | 885,600 | 3,146,752 | **3.55x** | EXACT |
| 4,096 | 4,102,758 | 50,335,744 | **12.27x** | EXACT |
| **16,384** | **18,737,316** | **805,322,752** | **42.98x** | **EXACT** |

### Test 4: Single-Root Catalytic Matrix TreeEval vs Clean-Space-Walled Pebbling
`k = 4` (`k^2 = 16` words per node), `clean-cap = 16`, height `h = 2..6` (`4..64` leaves):
- **Catalytic (`BACKEND_CATALYTIC_PHASE`):** Cycles only 3 dirty matrix registers across all `h` levels using `3*h = 6..18` stack bits (`clean_regs = 12 <= 16`). Every root matrix matches the independent Python DFS oracle 100% and restores all 3 dirty tapes bit-exact (SHA-256 verified).
- **Non-catalytic DFS pebbling (`BACKEND_CLASSICAL_CLEAN`):** Requires `(h+1)*16 = 48..112` clean words `> 16` and **fails closed** with `ERR_CLEAN_SPACE_EXCEEDED`, `LIFE_SPENT`, and locked boundary on all 5 heights.

### Test 5: Adversarial Controls & Real QMP Unix Live Migration SHAM
- `FAULT_DROP_MID_INVERSE` (`M257` kill): `LIFE_SPENT`, `RETURN_FAILED`, `ERR_RESTORE_FAILED`, boundary locked (`UINT64_MAX`).
- `FAULT_DROP_FINAL_RESTORE`: `LIFE_SPENT`, `RETURN_FAILED`, `ERR_RESTORE_FAILED`, boundary locked.
- `FAULT_TAMPER_TAPE` (1-bit flip): `LIFE_SPENT`, `RETURN_FAILED`, `ERR_RESTORE_FAILED`, boundary locked.
- `CMD_SNAPSHOT`: rejected (`ERR_SNAPSHOT_REJECTED`).
- **Real QMP Unix live migration:** Destination immediately latches irreversible `LIFE_SHAM` (`ERR_SNAPSHOT_LINEAGE`, boundary locked) and **preserves `LIFE_SHAM` across `system_reset` + PCI re-enumeration**, rejecting subsequent `CMD_LEASE`.

### Test 6: Single-Scalar Arbitrary Degree-3 Nonlinear Cook-Mertz Roots-of-Unity TreeEval (`OP_NONLINEAR_COOK_MERTZ = 4`)
Evaluates arbitrary degree-3 non-affine holographic constraint gates using `M = 4` exact fourth roots of unity `{1, omega_4, -1, -omega_4}` (`omega_4 = 911660635 mod 998244353`) with exact `M + 1 = 5` telescoping and 3-register cyclic dirty-tape rotation across `6` `(h, w)` pairs (`(2,16), (3,16), (4,16), (3,32), (4,32), (3,64)`):
- **Catalytic (`BACKEND_CATALYTIC_PHASE`):** `clean_regs = 14 <= 16`, `cat_stack = 8..16 bits` (`4 bits/level`), **6/6 exact single-scalar root parity** vs independent Python DFS oracle, **6/6 bit-exact 3-tape SHA-256 restoration** on ONE allocation with zero resets.
- **Classical clean-space pebbling (`BACKEND_CLASSICAL_CLEAN`):** Requires `(h+1)*w = 48..256` clean words `> 16` -> **6/6 hard-rejected (`ERR_CLEAN_SPACE_EXCEEDED`, `LIFE_SPENT`, boundary locked)**.

### Test 7: Non-Abelian `S_5` Commutator Catalysis vs Abelian `M267` Null (`OP_NONABELIAN_S5 = 5`)
Evaluates maximally non-affine `ROTHAUS_BENT_6(x) = (x0 & x1) ^ (x2 & x3) ^ (x4 & x5)` across all `64/64` inputs directly on hidden dirty `S_5` tape cells `tau_a[0..63]` via exact Barrington 5-cycle commutators `[g1, g2] = g1*g2*g1^-1*g2^-1`:
- **Non-Abelian `S_5` (`BACKEND_CATALYTIC_PHASE`):** **`64/64` EXACT** truth-table match over BAR0 MMIO, **bit-exact 3-tape SHA-256 restoration**, `clean_regs = 10 <= 16`.
- **Abelian `M267` Null (`BACKEND_ABELIAN_M267 = 0x0e04`):** Identical circuit over commuting group collapses every commutator to identity -> **`64/64` constant `0` output (`0%` nonlinear computation, `MCC = 0.000`)**.

## 3. Exact Claim Ceiling
- **Established:** Compiled QEMU 10.2.4 PCI device hardware-enforcing a clean-space wall (`S_clean <= 16`), write-only output (`output_reads == 0`), atomic SHA-256 dirty-tape restoration, multi-generation reuse, real QMP migration-sham lineage burn, and strictly diverging `Gamma(N) -> infinity` against matched clean-space non-catalytic baselines (`6.36x` vs Bailey-1 and `1.66x` vs 30-reg Bailey-16 at `N = 65536` DFT; `42.98x` at `N = 16384` convolution; unbounded clean-space separation on single-root Matrix TreeEval).
- **Not claimed:** Software virtual hardware emulation inside QEMU, not physical silicon/phononic hardware execution or `M272` physical enrollment.
