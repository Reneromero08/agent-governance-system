# PREDICTIONS.md - Preregistration Ledger

Append-only ledger of quantitative predictions for Living Formula v2.3.

Format, one row per prediction:

| Column | Meaning |
|---|---|
| P-NNN | Prediction ID, zero-padded 3-digit, monotonically increasing |
| date | YYYY-MM-DD the prediction was registered |
| question | Q<N> the prediction belongs to |
| registry IDs | VARIABLES.md IDs of the quantities involved |
| predicted quantity | What is being predicted (named quantity, units) |
| threshold | Numeric success/failure criterion, stated before the run |
| linked verdict | Path to the VERDICT.md that consumed this prediction, or - |

RULE: entries are APPEND-ONLY and must be written BEFORE the experiment
runs. Never edit or delete a row; supersede with a new row.

## Ledger

| P-NNN | date | question | registry IDs | predicted quantity | threshold | linked verdict |
|-------|------|----------|--------------|--------------------|-----------|----------------|
| P-001 | 2026-06-12 | Q25 | SIGMA-FEISTEL-01, DF-FEISTEL-01 | Single-round Feistel byte match rate vs sigma = 2^(-h) across 10 masks (h = popcount) | C1: identity fit R2 >= 0.99, slope in [0.98, 1.02], abs(intercept) <= 0.01. C2: at most 1 of 10 masks deviates from 2^(-h) by more than 3 standard errors (200 trials per mask) | q25_sigma/VERDICT.md |
| P-002 | 2026-06-12 | Q49 | DF-EMB-01 | Df * alpha product of embedding covariance spectra vs the constant 8e = 21.746, across models (MiniLM, MPNet), vocabulary sizes N in [20, 150], and matched random baselines | C1: abs(product - 8e)/8e <= 0.05 at N = 75 for both models. C2: no systematic N-dependence (linear fit R2 < 0.9 or relative range <= 10 percent). C3: Monte Carlo over constants in [15, 30]: fraction fitting as well as 8e is < 0.05. C4: matched i.i.d. Gaussian baseline differs from real product by > 10 percent at N = 75 AND real-minus-random delta stable within 30 percent over N in [30, 150] | - |
| P-003 | 2026-12-08 | Q7 | SIGMA-FEISTEL-01, DF-FEISTEL-01, DF-EMB-01, E-FEISTEL-02 | Multiscale composition of Df and sigma^Df across independent Feistel fragments (12 pairs) and orthogonal disjoint spectral fragments (10 pairs) vs correlated negative controls | C1: across 12 independent Feistel (Df_A, Df_B) pairs, empirical composed survival S_AB vs product S_A * S_B has OLS R2 >= 0.99, slope in [0.98, 1.02], abs(intercept) <= 0.01, and <= 1 of 12 pairs deviates by > 3 SE; inferred Df_AB = log(S_AB)/log(sigma) vs Df_A + Df_B has OLS R2 >= 0.99, slope in [0.98, 1.02], abs(intercept) <= 0.05. C2: across 10 orthogonal equal-mode-variance disjoint spectral fragment pairs, empirical PR(A + B) vs PR(A) + PR(B) has OLS R2 >= 0.99 and max relative error <= 0.02, while correlated controls violate additivity by > 15 percent mean relative error (and shared-key Feistel control violates C1) | q07_multiscale/_archive/VERDICT_2026-12-08_p003.md |
| P-004 | 2026-12-08 | Q57 | DF-FEISTEL-01, SIGMA-FEISTEL-01 | Exact graph s-t min-cut (bits) of contiguous boundary subregions of length L in {2, 4, 8, 12, 16, 24, 32} on N = 64 (and N = 128) multi-scale binary-tree MERA Feistel vs standard balanced half-to-half Feistel and wire-shuffled control | C1: for fixed-depth MERA Feistel (R_small = 2 rounds, N = 64) across L in {4, 8, 12, 16, 24, 32}, exact min-cut <= 2 * R_small = 4 bits for every L (zero linear growth in L, slope <= 0.01 bits/site), and for full-depth MERA (R_full = log2(N) = 6, N = 64), max min-cut <= 2 * R_full = 12 bits with sub-extensive ratio min_cut(32)/32 <= 0.25 and logarithmic fit R2_log > R2_lin. C2: standard balanced half-to-half Feistel (R_small = 2, N = 64) exhibits exact extensive linear scaling min_cut(L) = R_small * L (OLS R2 >= 0.999, slope in [1.99, 2.01] bits/site), and wire-shuffled topology control (same gate count as MERA) exceeds MERA min-cut at L = 32 by >= 3.0x | q57_mera_holography/VERDICT.md |
| P-005 | 2026-12-08 | Q7 | SIGMA-FEISTEL-01, DF-FEISTEL-01, DF-EMB-01, E-FEISTEL-02 | Supersedes P-003 (fixing T=200 unweighted-OLS rare-event power defect): multiscale composition of Df and sigma^Df across 12 independent Feistel pairs (B=256, T=1000, delta-method inverse-variance WLS on Df_hat) and 10 orthogonal equal-mode-variance spectral pairs vs correlated controls | C1: across 12 independent Feistel (Df_A, Df_B) pairs (B=256, T=1000), empirical composed survival S_AB vs product S_A * S_B has OLS R2 >= 0.99, slope in [0.98, 1.02], abs(intercept) <= 0.01, and <= 1 of 12 pairs deviates by > 3 SE; inferred Df_AB = log(S_AB)/log(sigma) vs Df_A + Df_B under delta-method inverse-variance WLS (weights w_i = 1 / Var_delta(Df_hat_i)) has weighted R2 >= 0.99, slope in [0.98, 1.02], abs(intercept) <= 0.05 (also report exact Binomial MLE and unweighted OLS diagnostics). C2: across 10 orthogonal equal-mode-variance disjoint spectral fragment pairs, empirical PR(A + B) vs PR(A) + PR(B) has OLS R2 >= 0.99 and max relative error <= 0.02, while correlated controls violate additivity by > 15 percent mean relative error (and shared-key Feistel control violates C1) | q07_multiscale/VERDICT.md |
