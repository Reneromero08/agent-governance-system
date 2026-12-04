# Source Manifest — Exp 51 Poseidon Zero-Test

**Frontier ID:** `51_poseidon_cryptanalysis_zero_test`  
**Manifest version:** 1  
**Frozen at:** 2026-07-18  
**Specification digest:** `d0c77aea734d90ae5583e82a27162a0b55cb0a6a2e414133db2bd06021abf648`

The machine-readable authority is [`source_manifest.json`](source_manifest.json).

---

## Official sources

| Role | Frozen source | SHA-256 |
|---|---|---|
| Initiative rules and prize status | `https://www.poseidon-initiative.info/` | `72b3302b55ee10e0b573ddd06de12936c5def5063469fc93c46608d341262d23` |
| Bounty specification | `khovratovich/poseidon-tools@60075da7.../bounties/docs/bounty2026.tex` | `f9186fcd4cbb440e83a2ff39379ad74600daad1fdbabd53833a137f70c2aba65` |
| Poseidon reference | `.../poseidon/poseidon.py` | `a73ff00d02ee3c36690e07ad8cc43389de61e37ce30e32ce087db03d24e827a0` |
| Grain LFSR reference | `.../poseidon/grain_lfsr.py` | `63e2a70d9a6e2e9817916f105753e1f5b810835963484fb088328e5b644f7284` |
| MDS reference | `.../poseidon/mds_matrix.py` | `0d9a53af90d256ee5961d05a7a2766268d814e3b4a1ec777f41f9dfb5cba0f66` |
| Exact Zero-test verifier | `.../bounties/zerotest_verifier.py` | `8907a3b868b911fc43d0ccda211256adf54a5f41629e8c353e896cf179e9c8d7` |

All repository paths above are frozen at:

```text
60075da7c0521d9493749a035b1f30d4eda37138
```

License: Apache-2.0.

---

## Frozen problem statement

Let:

```text
p = 2^31 - 2^24 + 1 = 2130706433
F_{p^2} = F_p[u] / (u^2 - 3)
```

Find a polynomial `P` of degree `1 <= deg(P) <= 7` over `F_{p^2}`. Flatten its eight extension-field coefficients into a 16-element base-field vector `P_hat`. Hash `P_hat` with Poseidon1 in compression mode using:

```text
state width t = 16
S-box exponent alpha = 3
full rounds RF = 6
partial rounds RP > 5
```

Group the 16 hash outputs into eight extension-field values `(a_0, ..., a_7)`. The exact acceptance condition is:

```text
P(a_0) = 0 in F_{p^2}
```

The official verifier consumes only the 16-element coefficient vector.

---

## Money and timing snapshot

```text
Zero-test advertised fund:       $40,000
2026 total bounty budget:        $150,000
Current public Zero-test record: RF=6, RP=8
First ranking phase:             August 1, 2026
Second ranking phase:            December 1, 2026
Program end:                     January 1, 2027
```

The first money-bearing target is therefore:

```text
RF=6, RP>=9 exact accepted witness
```

An RP=6 or RP=8 result remains valuable as calibration or mechanism evidence but does not beat the frozen public record.

---

## Publication and submission boundary

- Solutions are ranked by the highest partial-round count broken.
- Submitted solutions remain confidential except for the round count until publication.
- A technical report is due within one month after submission.
- Report and code must be public no later than January 1, 2027.
- Final eligibility must be rechecked immediately before submission.

---

## Known ambiguities

1. The public record gives `RP=8`, but the corresponding witness and method are confidential.
2. The repository README documents a sample `RP=6` configuration while the official program ranks all `RP>5` configurations.
3. Prize allocation within the $40,000 fund is discretionary.
4. The initiative page is mutable. A new source manifest is mandatory before submission.

---

## Freeze declaration

No claim-bearing run may mutate this manifest. Source changes create a new version and a new specification digest.
