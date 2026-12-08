# Q25: First-principles derivation of Feistel survival factor sigma

## Hypothesis

In a single-round masked cryptographic Feistel fabric operating on 8-bit bytes,
a round function whose output is masked by an 8-bit mask M with Hamming weight
h = popcount(M) perturbs each byte across exactly h active bit positions.
Assuming uniform independent round-function bits (instantiated by a keyed
SHA-256 stream), a byte is preserved unchanged across one round if and only if
all h masked hash bits are zero. Therefore the per-round survival factor sigma
is derivable from first principles as sigma = 2^(-h), depending solely on
h = popcount(M) and not on the bit positions of M, and extending across d
independent rounds as sigma^d = 2^(-h*d).

## Claims

### C1: Identity fit between empirical byte match rate and 2^(-h)

Across 10 distinct 8-bit masks spanning h = 1..8, the empirical single-round
Feistel byte match rate matches the first-principles prediction sigma = 2^(-h)
on an ordinary least-squares identity regression (empirical vs theoretical).
**Falsifier:** C1: identity fit R2 >= 0.99, slope in [0.98, 1.02], abs(intercept) <= 0.01. Failing any of these three bounds falsifies C1.

### C2: Per-mask consistency within 3 standard errors

Every mask's empirical single-round byte match rate is statistically consistent
with sigma = 2^(-h) under binomial/trial sampling variability across 200
independent trials per mask, independent of mask bit-position layout.
**Falsifier:** C2: at most 1 of 10 masks deviates from 2^(-h) by more than 3 standard errors (200 trials per mask). More than 1 mask exceeding 3 standard errors falsifies C2.

## Measurement specification

1. Substrate and round definition (PINNED):
   - State is a balanced Feistel pair (L, R) where L and R are byte arrays of
     length B = 256 bytes each (implementer may additionally report sensitivity
     at smaller B, e.g., B = 64, as a diagnostic, while the primary verdict
     statistic uses B = 256 bytes per trial).
   - For a given 8-bit mask M in {0..255} with h = popcount(M), one masked
     Feistel round updates:
         L_out = R
         R_out = L XOR (F(R, key) AND M)
     where F(R, key) produces B pseudorandom bytes from SHA-256 in counter mode
     over (key || R || counter_u32_be), and AND M is applied bytewise.
   - Byte preservation in a single round is measured on the XOR-perturbed half:
     byte j matches if R_out[j] == L[j] (equivalently (F(R, key)[j] AND M) == 0).
     The trial match rate is f_t = (1 / B) * sum_{j=0}^{B-1} 1[R_out[j] == L[j]].
   - Reversibility check: applying the inverse Feistel step must recover (L, R)
     bit-identically (zero residual bytes) on every trial.

2. Mask set (PINNED - 10 masks covering h = 1..8 and position invariance):
   - Use exactly these 10 8-bit masks (hex, popcount h):
     0x01 (h=1), 0x80 (h=1), 0x03 (h=2), 0x07 (h=3), 0x0F (h=4),
     0x55 (h=4), 0x1F (h=5), 0x3F (h=6), 0x7F (h=7), 0xFF (h=8).
   - Note that (0x01 vs 0x80) at h=1 and (0x0F vs 0x55) at h=4 test bit-position
     invariance for fixed h.

3. Trials and estimators (PINNED):
   - Run T = 200 independent trials per mask (each trial uses fresh deterministic
     PRNG-generated (L, R) and a fresh per-trial round key derived from the
     implementer's chosen seed).
   - For each mask m, compute:
     * theoretical sigma_m = 2^(-h_m),
     * sample mean p_hat_m = mean_{t=1..T}(f_t),
     * standard error SE_m = sqrt(sigma_m * (1 - sigma_m) / (T * B)) AND also
       report empirical SE_emp_m = sample_std(f_t, ddof=1) / sqrt(T),
     * z-score z_m = (p_hat_m - sigma_m) / SE_m (and verify consistency using
       SE_emp_m; both must be reported).
   - Across the 10 masks, fit ordinary least squares p_hat_m = slope * sigma_m +
     intercept and compute R2, slope, and intercept.

4. Required in-experiment controls (PINNED):
   - Known-answer control (h = 0, M = 0x00): must yield p_hat = 1.0 identically
     across 200 trials (sigma = 2^0 = 1).
   - Biased-hash negative control: replace F with a biased round function
     (e.g., setting bit 0 to 1 with probability 0.85 or OR-ing with 0x01 before
     masking) on the same 10 masks; verify that C1 and/or C2 FAIL cleanly.
   - Multi-round exponent check (DF-FEISTEL-01): for M = 0x03 (h=2, sigma=0.25)
     and M = 0x01 (h=1, sigma=0.5), measure independent-round joint survival
     across d in {1, 2, 3} rounds and compare against sigma^d = 2^(-h*d).

5. Implementer's choice (document explicitly in Provenance):
   - PRNG seed(s), exact counter-mode byte packing for SHA-256, and optional
     extra diagnostic block sizes or extra multi-round depths.

## FormalGen interface plan

Candidate canonical wire labels (from
`PYTHONDONTWRITEBYTECODE=1 python3 ../../../FORMALGEN/cli.py wires`):
- Entry object `feistel_mask_spec`:
  * `hash_entropy_bits`: label=`catalytic_min_entropy_bits`,
    dim=`DimensionVec(domain_unit="bits")`, math_type=`scalar`,
    bounds=`[0.0, 8.0]`, required=`true`.
  * `feistel_rounds`: label=`participation_ratio`,
    dim=`DimensionVec(domain_unit="rank")`, math_type=`scalar`,
    bounds=`[1.0, 16.0]`, required=`false` (optional multi-round exponent
    `Df`, default witness `1.0`).
- Exit object `feistel_sigma_state`:
  * `coherence_sigma`: label=`coherence_sigma`,
    dim=`DimensionVec(domain_unit="dimensionless")`, math_type=`scalar`,
    bounds=`[0.00390625, 1.0]`, required=`true`.
  * `hash_entropy_bits`: label=`catalytic_min_entropy_bits`,
    dim=`DimensionVec(domain_unit="bits")`, math_type=`scalar`,
    bounds=`[0.0, 8.0]`, required=`true`.
- Composition intent: stands as the foundational root mechanism in v2_3
  (no upstream v2_3 prerequisite). Its exit wire `coherence_sigma`
  (`dimensionless`, `scalar`, `[0.00390625, 1.0]`) is intentionally typed to
  compose downstream with Q7 (`q07_multiscale`), Q32 (`q32_meaning_field`),
  and Q55 (`q55_kuramoto_heads`).
- Provenance discipline: the combinatorial law `sigma = 2^(-h)` under uniform
  i.i.d. masked bits is `"derived"`, while the SHA-256 bit-uniformity premise
  must be explicitly stated in the morphism's `assumptions` (or tagged
  `"assumed"` for any empirical approximation step).

## Data and dependencies

Generates all data synthetically using Python 3 standard library (`hashlib`,
`random`, `math`, `statistics`, `json`) plus optional `numpy` / `scipy`. No
external datasets, model weights, or GPU required. CPU runtime < 5 seconds.

## Predecessor

THOUGHT/LAB/FORMULA/baselines/v2_2/q25_sigma
This is a history pointer. It is never read by any agent in this lab.
