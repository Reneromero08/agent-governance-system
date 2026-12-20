MOONSHOT_BRANCH: c_wall_2_multitape
CORE_TARGET: C-Wall 3 (Composite-Modulus Z_6 Matching-Vector PIR Catalytic TreeEval on General Random-Oracle Gate Tables)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic research audit only

# C-Wall 3 Attack Report: Composite-Modulus Z_6 Matching-Vector PIR Catalytic TreeEval on General Random-Oracle Gate Tables

## Explicit Crossing Target & Verdict

- **Crossing Target:** Break both the `Omega(4^h)` uncomputation cliff and Cook-Mertz's `O(log h * log log h)` clean-space overhead on **general random-oracle gate tables** (`g_u: {0,1}^{d*b} -> {0,1}^b`) using composite-modulus `Z_6` matching-vector PIR (Grolmusz / Efremenko / TR26-022 style) catalytic evaluation, achieving `S_clean = O(b + h)`, polynomial time `T_eval = poly(n)`, and compressing catalytic space `S_cat` below `exp(O(sqrt(b)))` toward `poly(b, h)`.
- **Verdict:** `"crossing_achieved": false`
- **Branch Status:** `BRANCH_STATUS: OPEN`
- **Compiler:** `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`
- **Date:** 2026-12-18

## Pinned Mathematical Obstruction

Two compounding barriers prevent crossing on general random-oracle `d`-ary `TreeEval` (`d = 2`):

1. **Grolmusz `Z_6` Matching-Vector Dimension Barrier (`S_cat = exp(Theta(sqrt(b * log b)))` vs. `poly(b)`):**
   Composite-modulus `Z_6` matching-vector families (`<u_i, v_i> = 0 mod 6`, `<u_i, v_j> in {1, 3, 4} mod 6` for `i != j`) genuinely compress catalytic query storage *below* one-hot truth-table dimension `N = 2^(2b)` (`0.925781x` at `b = 4`, `0.510498x` at `b = 6`, `0.061844x` at `b = 8`, and `log2(S_cat) = 24.6429` vs. `32.0` at `b = 16`). However, the required matching-vector dimension `m_mv(N) = sum_{r=0}^{q1-1} C(n, r) + sum_{r=0}^{q2-1} C(n, r)` grows superpolynomially in `b`: at `b = 12` (`N = 2^24`), `S_cat = 3,858,009` bits (`26,791.7292x` of `b^2 = 144`), and at `b = 16` (`N = 2^32`), `S_cat = 26,197,437` bits (`102,333.7383x` of `b^2 = 256`). Truncating the `Z_6` MV dimension below the full Grolmusz bound (`k < 79` at `b = 4`) destroys the matching-vector inner-product separation and collapses exact random-oracle gate PIR recovery from `1.000000` down to `0.152344..0.582031`.
2. **Uncomputation Call-Tree Cliff (`Omega(4^h)`):**
   Although the `Z_6` MV-PIR decoder over `F_7` (`omega = 3 mod 7`, `P4(X) = 1 + X + 3X^2 + 3X^3`, 3 adaptive queries `t = 1, 2, 3` plus 1 static parity query `t = 0`) recovers every general random-oracle gate bit exactly with `15/15` root matches, `15/15` parity matches, and `15/15` bit-exact restoration of the 4,096-byte SplitMix64 catalytic tape, each non-linear internal node must still compute both children and reverse-uncompute both children to restore multiplexed catalytic slots. This yields exact recursive call count `T_eval(h) = (4^(h+1) - 1) / 3` (`5,461` calls at `h = 6`, which is `85.3281x` of `d^h = 64` and `1.3333x` of `4^h = 4,096`).

## Pillar 1: Explicit `Z_6` Matching-Vector Families & Catalytic `TreeEval` (`d = 2`)

Constructed via CRT + Lucas's theorem + Vandermonde expansion:
`P_2(t) = 1 - C(t - w - 1, q1 - 1) mod 2`, `P_3(t) = 1 - C(t - w - 1, q2 - 1) mod 3`, `P(t) = 3*P_2(t) + 4*P_3(t) mod 6`.

| b | N = 2^(2b) | (n, w, q1, q2) | m2 | m3 | m_mv | S_cat = 3*m_mv (bits) | Ratio vs One-Hot | Ratio vs b^2 | Explicit MV Verified |
|---:|---:|:---:|---:|---:|---:|---:|---:|---:|:---:|
| 4 | 256 | (11, 5, 2, 3) | 12 | 67 | 79 | 237 | 0.925781 | 14.8125 | true (256/256 diag, 256/256 off) |
| 6 | 4,096 | (15, 7, 4, 3) | 576 | 121 | 697 | 2,091 | 0.510498 | 58.0833 | true (128/128 diag, 128/128 off) |
| 8 | 65,536 | (19, 9, 4, 3) | 1,160 | 191 | 1,351 | 4,053 | 0.061844 | 63.3281 | true (128/128 diag, 128/128 off) |

Selected catalytic `TreeEval` runs on general random-oracle gate tables (all `15/15` instances achieved exact root match, exact parity match, and 100% catalytic tape restoration):

| b | h | ref_root | cat_root | eval_calls | d^h | 4^h | Ratio vs d^h | Ratio vs 4^h | pir_queries | S_clean (bits) | Cook-Mertz L(h,b) | S_cat (bits) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 14 | 14 | 21 | 4 | 16 | 5.2500 | 1.3125 | 20 | 11 | 13 | 237 |
| 4 | 4 | 11 | 11 | 341 | 16 | 256 | 21.3125 | 1.3320 | 340 | 16 | 17 | 237 |
| 4 | 6 | 7 | 7 | 5,461 | 64 | 4,096 | 85.3281 | 1.3333 | 5,460 | 20 | 20 | 237 |
| 6 | 4 | 50 | 50 | 341 | 16 | 256 | 21.3125 | 1.3320 | 340 | 18 | 21 | 2,091 |
| 6 | 6 | 25 | 25 | 5,461 | 64 | 4,096 | 85.3281 | 1.3333 | 5,460 | 22 | 24 | 2,091 |
| 8 | 4 | 170 | 170 | 341 | 16 | 256 | 21.3125 | 1.3320 | 340 | 20 | 25 | 4,053 |
| 8 | 6 | 0 | 0 | 5,461 | 64 | 4,096 | 85.3281 | 1.3333 | 5,460 | 24 | 28 | 4,053 |

## Pillar 2: Grolmusz `Z_6` MV Dimension Scaling & Truncation Soundness Collapse

### Dimension Scaling (`N = 2^(2b)`)

| b | log2(N) | (n, w, q1, q2) | m_mv | S_cat = 3*m_mv (bits) | log2(S_cat) | log2(One-Hot) | sqrt(logN * loglogN) | poly_b2 | Ratio vs b^2 |
|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 8.0 | (11, 5, 2, 3) | 79 | 237 | 7.8887 | 8.0 | 4.8990 | 16 | 14.8125 |
| 6 | 12.0 | (15, 7, 4, 3) | 697 | 2,091 | 11.0300 | 12.0 | 6.5589 | 36 | 58.0833 |
| 8 | 16.0 | (19, 9, 4, 3) | 1,351 | 4,053 | 11.9848 | 16.0 | 8.0000 | 64 | 63.3281 |
| 10 | 20.0 | (23, 11, 4, 3) | 2,325 | 6,975 | 12.7680 | 20.0 | 9.2972 | 100 | 69.7500 |
| 12 | 24.0 | (27, 13, 8, 3) | 1,286,003 | 3,858,009 | 21.8794 | 24.0 | 10.4900 | 144 | 26,791.7292 |
| 16 | 32.0 | (35, 17, 8, 3) | 8,732,479 | 26,197,437 | 24.6429 | 32.0 | 12.6491 | 256 | 102,333.7383 |

### Soundness Collapse Under Dimension Truncation (`b = 4`, `N = 256`, full `m_mv = 79`)

| k_dim | diag_zero_rate | off_in_S_rate | off_zero_collision_rate | pir_exact_accuracy |
|---:|---:|---:|---:|---:|
| 4 | 0.500000 | 0.517188 | 0.482812 | 0.203125 |
| 8 | 0.492188 | 0.505790 | 0.494210 | 0.152344 |
| 16 | 0.230469 | 0.971507 | 0.028493 | 0.449219 |
| 32 | 0.277344 | 0.796415 | 0.170496 | 0.195312 |
| 48 | 0.140625 | 0.794577 | 0.173713 | 0.242188 |
| 64 | 0.589844 | 0.897978 | 0.019301 | 0.582031 |
| 79 | 1.000000 | 1.000000 | 0.000000 | 1.000000 |

## Pillar 3: Independent FIPS 180-4 SHA-256 Verifier & Kill Controls

- **Nominal (`rc = 0`):** `15/15` root matches, `15/15` catalytic tape restorations.
  - SHA-256 digest (C99 FIPS 180-4, cross-checked identically by Python `hashlib.sha256`):
    `745121da8ad75a9a272ebbb7772bef9268f30490e3f9948318767240e80436e3`
- **Kill Control `--kill-root` (`rc = 2`):** `14/15` root matches, `15/15` tape restorations.
  - SHA-256 digest: `589b7ae2ecfdd0c4db70feee4ba42fbc8980dcf1667ae1ac35a336cb9ce65a61`
- **Kill Control `--kill-tape` (`rc = 3`):** `15/15` root matches, `14/15` tape restorations.
  - SHA-256 digest: `8d029644db001e8924c636e7714d0763469d1496e99b48de1abcf921a9e6c7df`
