---
schema: verdict/v2
question: Q25
slug: q25_sigma
date: "2026-12-08"
status: VERIFIED
verification: primed
packet_sha256: null
predecessor: THOUGHT/LAB/FORMULA/baselines/v2_2/q25_sigma
method_summary: "Independent SHA-256 counter-mode masked 8-bit Feistel verification across 10 pinned masks (h=1..8, B=256, T=200), B=64 sensitivity, 3 controls (M=0x00, bit-0 bias, multi-round DF-FEISTEL-01), and Lean 4.35 FormalGen custody."
registry_ids:
  - SIGMA-FEISTEL-01
  - DF-FEISTEL-01
prediction_ids:
  - P-001
claims:
  - id: C1
    text: "Across 10 distinct 8-bit masks spanning h = 1..8, the empirical single-round Feistel byte match rate matches the first-principles prediction sigma = 2^(-h) on an ordinary least-squares identity regression (empirical vs theoretical)."
    status: VERIFIED
    falsifier: "C1: identity fit R2 >= 0.99, slope in [0.98, 1.02], abs(intercept) <= 0.01. Failing any of these three bounds falsifies C1."
    key_results:
      - "R2=0.99998383"
      - "slope=0.997425"
      - "intercept=+0.000187"
      - "R2_id=0.99997582"
    evidence:
      - results/q25_metrics.json
      - results/evidence_q25.json
      - q25_sigma.mechanism.json
      - scripts/run_q25_sigma.py
  - id: C2
    text: "Every mask's empirical single-round byte match rate is statistically consistent with sigma = 2^(-h) under binomial/trial sampling variability across 200 independent trials per mask, independent of mask bit-position layout."
    status: VERIFIED
    falsifier: "C2: at most 1 of 10 masks deviates from 2^(-h) by more than 3 standard errors (200 trials per mask). More than 1 mask exceeding 3 standard errors falsifies C2."
    key_results:
      - "outliers_theory=0/10"
      - "outliers_empirical=0/10"
      - "max|z_th|=2.0828"
      - "max|z_emp|=2.2259"
      - "z_diff_th=+0.4938"
      - "z_diff_th=-0.4260"
    evidence:
      - results/q25_metrics.json
      - results/evidence_q25.json
      - q25_sigma.mechanism.json
      - scripts/run_q25_sigma.py
evidence_manifest:
  - path: q25_sigma.mechanism.json
    sha256: 2adf3ad293e676a9f994b9fec467dbfa84750d12d44dab6ef29c3bad04865118
  - path: results/evidence_q25.json
    sha256: 080fa52f5d04113e709be08485e9aae2ec699e733b8b94fbbd452454ea1a8dcc
  - path: results/q25_metrics.json
    sha256: 340d734ad9be0fa3fffece8f9eba2f77bd662a5528d969f1fd6d83ce459d3540
  - path: scripts/run_q25_sigma.py
    sha256: 8d2556ed865b2989cec4e81911f3f4da60f991d90fa8aac5de8440b5f9adb206
verifications:
  - date: "2026-12-08"
    mode: primed
    result: VERIFIED
  - date: "2026-12-08"
    mode: refute
    result: UNREFUTED
  - date: "2026-12-08"
    mode: refute
    result: UNREFUTED
formalgen_mechanism: q25_sigma.mechanism.json
formalgen_receipt_sha256: 662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13
formalgen_lean_lock_sha256: 7754bbc6c3dc232c3a68270f0b0c44f8fa8931f13cb7731b425490fdab6cbfc9
---

# Q25 (q25_sigma): First-Principles Derivation of Feistel Survival Factor sigma

## Hypothesis

In a single-round masked cryptographic Feistel fabric operating on 8-bit bytes,
a round function whose output is masked by an 8-bit mask M with Hamming weight
h = popcount(M) perturbs each byte across exactly h active bit positions.
Assuming uniform independent round-function bits (instantiated by a keyed
SHA-256 counter-mode stream), a byte is preserved unchanged across one round if
and only if all h masked hash bits are zero. Therefore the per-round survival
factor sigma (`SIGMA-FEISTEL-01`) is derivable from first principles as
sigma = 2^(-h), depending solely on h = popcount(M) and not on the bit
positions of M, and extending across d independent rounds (`DF-FEISTEL-01`) as
sigma^d = 2^(-h * d).

## Claims

- **C1 (VERIFIED):** Across 10 distinct 8-bit masks spanning h = 1..8, the
  empirical single-round Feistel byte match rate matches the first-principles
  prediction sigma = 2^(-h) on an ordinary least-squares identity regression
  (empirical vs theoretical).
  - Falsifier (`P-001`): `R2 >= 0.99`, `slope in [0.98, 1.02]`,
    `abs(intercept) <= 0.01`. Failing any of these three bounds falsifies C1.
- **C2 (VERIFIED):** Every mask's empirical single-round byte match rate is
  statistically consistent with sigma = 2^(-h) under binomial/trial sampling
  variability across 200 independent trials per mask, independent of mask
  bit-position layout.
  - Falsifier (`P-001`): at most 1 of 10 masks deviates from 2^(-h) by more
    than 3 standard errors (200 trials per mask). More than 1 mask exceeding
    3 standard errors falsifies C2.

## Method

1. **Masked balanced Feistel substrate (`SIGMA-FEISTEL-01`):**
   Each trial generates fresh deterministic random halves `(L, R)` of length
   `B = 256` bytes each and a fresh 32-byte round key `key`. One masked round
   computes `L_out = R` and `R_out = L XOR (F(R, key) AND M)`, where
   `F(R, key)` generates `B` pseudorandom bytes via SHA-256 in counter mode
   over `key || R || uint32_be(counter)` for `counter = 0, 1, ...` (8 SHA-256
   blocks at `B = 256`; 2 blocks at `B = 64`). Byte survival on trial `t` is
   `f_t = (1 / B) * sum_j 1[R_out[j] == L[j]]` (verified identical to
   `1[(F(R, key)[j] & M) == 0]`). The exact inverse Feistel step
   `R_rec = L_out`, `L_rec = R_out XOR (F(L_out, key) AND M)` is applied on
   every trial to confirm zero residual bytes.
2. **Pinned 10-mask sweep and estimators:**
   Across `0x01` (h=1), `0x80` (h=1), `0x03` (h=2), `0x07` (h=3), `0x0F` (h=4),
   `0x55` (h=4), `0x1F` (h=5), `0x3F` (h=6), `0x7F` (h=7), and `0xFF` (h=8),
   we run `T = 200` independent trials per mask (`51,200` byte evaluations per
   mask at `B = 256`). For each mask `m` we compute `p_hat_m = mean(f_t)`,
   theoretical binomial `SE_m = sqrt(sigma_m * (1 - sigma_m) / (T * B))`,
   empirical `SE_emp_m = sample_std(f_t, ddof=1) / sqrt(T)`, and both z-scores
   `z_th = (p_hat_m - sigma_m) / SE_m` and `z_emp = (p_hat_m - sigma_m) / SE_emp_m`.
   Ordinary least squares fits `p_hat_m = slope * sigma_m + intercept` across
   the 10 masks. Two-sample z-tests on `(0x01 vs 0x80)` at `h = 1` and
   `(0x0F vs 0x55)` at `h = 4` explicitly test bit-position invariance.
3. **Diagnostic sensitivity and three pinned controls:**
   - Diagnostic block-size sensitivity sweep at `B = 64` bytes per half (`T = 200`).
   - Control 1 (known-answer): `M = 0x00` (`h = 0`, `sigma = 1.0`), `T = 200`, `B = 256`.
   - Control 2 (biased-hash negative control): replace `F` with a deterministic
     SHA-256 bit-0 biased stream forcing bit 0 to `1` with probability
     `218 / 256 = 0.8515625` (preserving exact Feistel invertibility while
     breaking bit uniformity on every mask containing bit 0), evaluated on the
     same 10 masks.
   - Control 3 (multi-round `DF-FEISTEL-01`): for `M in {0x01, 0x03}` and
     `d in {1, 2, 3}` rounds with fresh per-round 32-byte keys, measure joint
     unperturbed byte survival across all `d` rounds
     `1[all(R_r[j] == L_{r-1}[j] for r=1..d)]` against `sigma^d = 2^(-h * d)`
     and check exact `d`-round inversion recovery of `(L_0, R_0)`.
4. **FormalGen mechanism and Lean 4.35 certification:**
   Authored `q25_sigma.mechanism.json` with canonical wires
   `feistel_mask_spec` (`hash_entropy_bits`: `catalytic_min_entropy_bits`,
   optional `feistel_rounds`: `participation_ratio`) -> `feistel_sigma_state`
   (`coherence_sigma`, `hash_entropy_bits`), explicit linear constraints and
   witnesses, and `"derived"` provenance for `coherence_sigma = 2^(-hash_entropy_bits)`
   with explicit PRF bit-uniformity assumptions. Sealed `results/evidence_q25.json`
   via `certify_mechanism_with_evidence(...)` against 9 `NumericalTestSpec`
   checks matching all preregistered C1/C2/control/reversibility criteria.

## Results

### Primary Execution (Verbatim)

Command (run from `THOUGHT/LAB/FORMULA/active/v2_3`):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 q25_sigma/scripts/run_q25_sigma.py
```

Exit code: `0`

Verbatim stdout:

```text
=== Q25 (q25_sigma) Feistel Survival Factor Verification ===
Primary config: B=256, T=200, seed=20261208
Mask  h  sigma_th    p_hat       SE_th       SE_emp      z_th      z_emp     >3SE(th/emp)
0x01  1  0.50000000  0.49949219  0.00220971  0.00235929   -0.2298   -0.2152  0/0
0x80  1  0.50000000  0.49794922  0.00220971  0.00228493   -0.9281   -0.8975  0/0
0x03  2  0.25000000  0.24986328  0.00191366  0.00194218   -0.0714   -0.0704  0/0
0x07  3  0.12500000  0.12566406  0.00146158  0.00152879   +0.4543   +0.4344  0/0
0x0F  4  0.06250000  0.06261719  0.00106977  0.00105075   +0.1095   +0.1115  0/0
0x55  4  0.06250000  0.06326172  0.00106977  0.00105831   +0.7120   +0.7197  0/0
0x1F  5  0.03125000  0.02964844  0.00076895  0.00071953   -2.0828   -2.2259  0/0
0x3F  6  0.01562500  0.01574219  0.00054809  0.00054608   +0.2138   +0.2146  0/0
0x7F  7  0.00781250  0.00787109  0.00038910  0.00039982   +0.1506   +0.1466  0/0
0xFF  8  0.00390625  0.00433594  0.00027567  0.00029278   +1.5587   +1.4676  0/0
Primary C1 OLS: R2=0.99998383, slope=0.997425, intercept=+0.000187, R2_id=0.99997582 -> VERIFIED
Primary C2 3-SE: outliers_theory=0/10, outliers_empirical=0/10, max|z_th|=2.0828, max|z_emp|=2.2259 -> VERIFIED
Position invariance (h=1, 0x01 vs 0x80): delta=+0.001543, z_diff_th=+0.4938, z_diff_emp=+0.4698
Position invariance (h=4, 0x0F vs 0x55): delta=-0.000645, z_diff_th=-0.4260, z_diff_emp=-0.4322
Diagnostic B=64 (seed=20261209): R2=0.99981655, slope=0.986536, intercept=+0.000294, outliers_th=0/10, outliers_emp=0/10
Control 1 (M=0x00, h=0, seed=20261210): p_hat=1.000000, min=1.000000, max=1.000000, rev_fail=0 -> PASS
Control 2 (biased bit0 p=0.8515625, seed=20261211): R2=0.679793, slope=0.647093, intercept=-0.019789, outliers_th=9/10, outliers_emp=9/10, C1_pass=False, C2_pass=False -> PASS (failed cleanly)
Control 3 (multi-round DF-FEISTEL-01, seed=20261212):
  0x01 (h=1) d=1: sigma^d=0.500000, p_hat=0.498633, SE_th=0.002210, SE_emp=0.002227, z_th=-0.6187, z_emp=-0.6138
  0x01 (h=1) d=2: sigma^d=0.250000, p_hat=0.248555, SE_th=0.001914, SE_emp=0.001845, z_th=-0.7553, z_emp=-0.7834
  0x01 (h=1) d=3: sigma^d=0.125000, p_hat=0.122578, SE_th=0.001462, SE_emp=0.001507, z_th=-1.6570, z_emp=-1.6069
  0x03 (h=2) d=1: sigma^d=0.250000, p_hat=0.248281, SE_th=0.001914, SE_emp=0.001873, z_th=-0.8981, z_emp=-0.9176
  0x03 (h=2) d=2: sigma^d=0.062500, p_hat=0.060879, SE_th=0.001070, SE_emp=0.001042, z_th=-1.5154, z_emp=-1.5562
  0x03 (h=2) d=3: sigma^d=0.015625, p_hat=0.015156, SE_th=0.000548, SE_emp=0.000531, z_th=-0.8552, z_emp=-0.8830
Control 3 summary: OLS R2=0.99998721, slope=0.999527, intercept=-0.001412, outliers_th=0/6, outliers_emp=0/6
Reversibility (all experiments): 7400/7400 trials bit-identical, residual_bytes=0
FormalGen certification: accepted=True, lean_status=lean_kernel_verified, numerical_tests=9/9
formalgen_lean_lock_sha256=7754bbc6c3dc232c3a68270f0b0c44f8fa8931f13cb7731b425490fdab6cbfc9
formalgen_receipt_sha256=662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13
Overall earned status: VERIFIED
```

### Summary of Findings

- **C1 (Identity fit):** Passed all three preregistered `P-001` bounds with
  wide margin (`R2=0.99998383 >= 0.99`, `slope=0.997425 in [0.98, 1.02]`,
  `abs(intercept)=0.000187 <= 0.01`; identity-line `R2_id=0.99997582`, RMSE
  `0.000910`).
- **C2 (Per-mask 3-SE consistency and position invariance):** `0/10` masks
  exceed 3 standard errors under either theoretical binomial SE
  (`max|z_th|=2.0828`, at `0x1F`) or empirical trial-level SE
  (`max|z_emp|=2.2259`, at `0x1F`). Empirical-to-theoretical SE ratios range
  from `0.936` to `1.068`, confirming i.i.d. binomial variance across trials.
  Equal-weight mask pairs show no bit-position effect: `0x01` vs `0x80` (`h=1`)
  gives `z_diff_th=+0.4938` (`z_diff_emp=+0.4698`); `0x0F` vs `0x55` (`h=4`)
  gives `z_diff_th=-0.4260` (`z_diff_emp=-0.4322`).
- **Diagnostic `B=64` sensitivity:** Remains consistent with both C1 and C2
  (`R2=0.99981655`, `slope=0.986536`, `intercept=+0.000294`, `0/10` outliers
  under both theoretical and empirical SE).
- **Controls and reversibility:**
  - Known-answer control (`M=0x00`, `h=0`) yields `p_hat=1.000000` identically
    on all 200 trials.
  - Biased-hash negative control (bit 0 forced to 1 with probability `218/256`)
    causes both C1 (`R2=0.679793`, `slope=0.647093`, `intercept=-0.019789`) and
    C2 (`9/10` masks exceeding 3 SE; only bit-0-free `0x80` survives) to fail
    cleanly while preserving 100% Feistel invertibility.
  - Multi-round `DF-FEISTEL-01` control across `M in {0x01, 0x03}` and
    `d in {1, 2, 3}` matches `sigma^d = 2^(-h * d)` with `0/6` 3-SE outliers
    (`OLS R2=0.99998721`, `slope=0.999527`, `intercept=-0.001412`).
  - Reversibility holds bit-identically across all `7400/7400` trials across
    every condition (`residual_bytes=0`).
- **Determinism and FormalGen custody:** Repeat execution produced byte-for-byte
  identical `results/q25_metrics.json` and `results/evidence_q25.json`.
  `FormalGenPipeline().register_mechanism(...)` accepted `q25_sigma` with
  `lean_status=lean_kernel_verified` (Lean 4.35.0) and `9/9` numerical tests
  passing.

## Status

**Status:** VERIFIED

Both C1 and C2 pass all preregistered `P-001` criteria and every pinned
in-experiment control, yielding overall `MIN(VERIFIED, VERIFIED) = VERIFIED`.

## Provenance

- **Authorship (Prime Rule compliance):** The informed verifier designed and
  wrote `q25_sigma/scripts/run_q25_sigma.py` and
  `q25_sigma/q25_sigma.mechanism.json` from scratch using only the Python 3
  standard library (`hashlib`, `json`, `math`, `random`, `statistics`,
  `struct`, `sys`, `pathlib`) plus the permitted cross-lab verification layer
  `THOUGHT/LAB/FORMALGEN/` and `THOUGHT/LAB/_lib/receipt.py`. No file under
  `THOUGHT/LAB/FORMULA/baselines/v2_2` or any other FORMULA version was opened,
  read, listed, copied, imported, or executed. The `predecessor` frontmatter
  path was copied verbatim as a history pointer only.
- **Context brief cited:**
  `q25_sigma/_packets/brief_2026-12-08.md`
  (`sha256: 85fa9770498669b80fd2d058ece1310f03093c65afbad5a5b7016c6b03bade52`).
- **Files read during verification (complete list):**
  - `THOUGHT/LAB/FORMULA/active/v2_3/q25_sigma/_packets/brief_2026-12-08.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q25_sigma/HYPOTHESIS.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/_meta/VERDICT_SCHEMA.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/_meta/prompts/informed_verifier_prompt.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/_meta/validate_verdict.py`
  - `THOUGHT/LAB/FORMULA/active/v2_3/_meta/questions.yaml`
  - `THOUGHT/LAB/FORMULA/active/v2_3/VARIABLES.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/PREDICTIONS.md`
  - `THOUGHT/LAB/FORMALGEN/formalgen/pipeline.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/loader.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/schema.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/lean_certifier.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/composer.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/diagnostics.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/typing_and_feasibility.py`
  - `THOUGHT/LAB/_lib/receipt.py`
  - Canonical wire inspection command:
    `PYTHONDONTWRITEBYTECODE=1 python3 THOUGHT/LAB/FORMALGEN/cli.py wires`
- **Implementer parameter and seed choices:**
  - PRNG (`random.Random` Mersenne Twister) seeds:
    `primary_b256=20261208`, `diagnostic_b64=20261209`,
    `control_known_answer_m00=20261210`, `control_biased_hash=20261211`,
    `control_multiround_df=20261212`.
  - Round keys: 32 bytes per trial/round (`rng.randbytes(32)`).
  - Counter-mode SHA-256 packing: `SHA-256(key_32B || R_bytes || struct.pack(">I", counter))`
    with `counter = 0, 1, ...`, truncated to `B` bytes.
  - Diagnostic block size: `B = 64` bytes per half (`T = 200` trials per mask).
  - Biased-hash negative control: deterministic gate stream
    `sha256_ctr_stream(b"BIAS_BIT0:" + key, R, B)` setting bit 0 to `1` iff
    `gate_byte < 218` (`P(bit 0 = 1) = 218 / 256 = 0.8515625`), preserving
    exact Feistel reversibility.
  - Multi-round `DF-FEISTEL-01` control: `M in {0x01, 0x03}`, `d in {1, 2, 3}`,
    `B = 256`, `T = 200`, fresh per-round 32-byte keys, measuring joint
    unperturbed byte survival across all `d` rounds with full `d`-round inverse
    verification.
- **Runtime environment:** Python `3.14.4`, Lean `4.35.0`
  (`leanprover/lean4:v4.35.0`).
