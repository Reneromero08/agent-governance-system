<!-- MOONSHOT_BRANCH: c_wall_4_weak_eth -->
<!-- CORE_TARGET: C-Wall 4 (Constructive Output-Free n/3-Split Tensor Contraction & SZ Zero-Testing SAT) -->
<!-- BRANCH_STATUS: OPEN -->
Research-Gate: diagnostic research audit only

# C-Wall 4 Constructive Attack Report: Output-Free n/3-Split Tensor Contraction & Schwartz-Zippel SAT

- **Date**: 2026-12-18
- **Research Gate**: diagnostic research audit only
- **Branch**: `c_wall_4_weak_eth` (`OPEN`)
- **Compiler Flags**: `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`

## 1. Executive Summary

This constructive attack directly targets the `Omega(2^n)` output-materialization bottleneck identified in the prior `n/2`-split RMM attack. By never materializing any `2^n` truth table or `2^{n/2} x 2^{n/2}` matrix, Mechanism 1 (`pillar1_output_free_tensor_sz_sat.c`) evaluates low-rank `n/3`-split polynomials over `GF(65521)` via randomized Schwartz-Zippel contractions and incremental binary-search self-reduction in `O(M * 2^{n/3})` operations. At `n = 24, r = 2` (`M = 16`), the zero-testing exponent drops strictly below `0.50` (`c_zero_test = 0.4956`), full witness extraction reaches `c_tensor = 0.5346`, and the operation reduction ratio reaches `2,304.25x` vs. both `2^n` and the `n/2`-split RMM floor with 100% exact witness verification.

Mechanism 2 (`pillar2_output_free_isolation_3sat.c`) tests whether output-free tensor contraction with `GF(65521)` Valiant-Vazirani-style random weighting breaks general 3-SAT. With 100% exact DPLL parity across all 32 instances (`n = 15, 18, 21, 24`), sparse 3-CNF (`m/n = 2.0`) achieves a `60.29x` reduction ratio vs. `2^n` (`b_eff = 1.6860`, `chi = 10,240`), whereas critical 3-SAT (`m/n = 4.26`) hits the primal-graph expander barrier: treewidth scales as `~0.73n` (`tw = 17.50`, `chi = 196,608` at `n = 24`), yielding `b_eff = 1.9445` (vs. DPLL `1.4322` and PPSZ `1.307`).

Mechanism 3 (`pillar3_catalytic_tensor_sat_verifier.c`) executes both mechanisms atop an opaque 4,096-byte SplitMix64 catalytic tape with bit-exact FIPS 180-4 SHA-256 verification vs. Python `hashlib.sha256` (`f1480e01b4f9a022dbdbfe3d63a1f925b9168c1a136767c0f36e8cd7d79b0113`) and verified kill controls (`--kill-corrupt-tape` `rc=2`, `--kill-skip-uncompute` `rc=3`).

## 2. Mechanism 1: Output-Free n/3-Split Tensor Contraction & SZ Circuit-SAT

| n | r | M | d_exact | Exact Parity | Witness Verified | avg_ops (ZT) | avg_ops (Total) | c_zero_test | c_tensor | Ratio vs 2^n / RMM |
|---|---|---|---------|--------------|------------------|--------------|-----------------|-------------|----------|--------------------|
| 15 | 2 | 16 | 8..14 | 4/4 (BF) | 2/2 | 610.50 | 1,726.50 | 0.6169 | 0.7169 | 18.98x |
| 15 | 3 | 24 | 8..14 | 4/4 (BF) | 2/2 | 899.25 | 2,401.50 | 0.6542 | 0.7486 | 13.64x |
| 18 | 2 | 16 | 8..14 | 4/4 (BF) | 2/2 | 1,110.00 | 2,706.00 | 0.5620 | 0.6334 | 96.88x |
| 18 | 3 | 24 | 8..14 | 4/4 (BF) | 2/2 | 1,735.50 | 4,165.50 | 0.5978 | 0.6680 | 62.93x |
| 21 | 2 | 16 | 8..14 | 4/4 (BF) | 2/2 | 2,394.00 | 4,789.50 | 0.5345 | 0.5822 | 437.86x |
| 21 | 3 | 24 | 8..14 | 4/4 (BF) | 2/2 | 3,126.00 | 6,624.00 | 0.5529 | 0.6045 | 316.60x |
| 24 | 2 | 16 | 8..14 | 4/4 | 2/2 | 3,810.00 | 7,281.00 | 0.4956 | 0.5346 | 2,304.25x |
| 24 | 3 | 24 | 8..14 | 4/4 | 2/2 | 6,716.25 | 12,507.00 | 0.5297 | 0.5671 | 1,341.43x |

## 3. Mechanism 2: Output-Free 3-SAT Tensor Contraction & Bond-Dimension Barrier

| Regime | m/n | n | m | DPLL Parity | avg_chi | avg_tw | avg_ops | c_exp | b_eff | DPLL b_eff | Ratio vs 2^n |
|--------|-----|---|---|-------------|---------|--------|---------|-------|-------|------------|--------------|
| sparse_2.0 | 2.00 | 15 | 30 | 4/4 | 192.00 | 7.50 | 7,842.25 | 0.8625 | 1.8181 | 1.4985 | 4.18x |
| sparse_2.0 | 2.00 | 18 | 36 | 4/4 | 768.00 | 9.50 | 28,820.50 | 0.8230 | 1.7691 | 1.4267 | 9.10x |
| sparse_2.0 | 2.00 | 21 | 42 | 4/4 | 2,048.00 | 10.75 | 71,613.25 | 0.7680 | 1.7029 | 1.3763 | 29.28x |
| sparse_2.0 | 2.00 | 24 | 48 | 4/4 | 10,240.00 | 13.25 | 278,275.00 | 0.7536 | 1.6860 | 1.3351 | 60.29x |
| critical_4.26 | 4.26 | 15 | 64 | 4/4 | 2,560.00 | 11.25 | 99,314.00 | 1.1066 | 2.1534 | 1.6632 | 0.33x |
| critical_4.26 | 4.26 | 18 | 77 | 4/4 | 8,192.00 | 13.00 | 542,809.75 | 1.0583 | 2.0825 | 1.5662 | 0.48x |
| critical_4.26 | 4.26 | 21 | 89 | 4/4 | 57,344.00 | 15.75 | 3,253,318.00 | 1.0302 | 2.0423 | 1.4958 | 0.64x |
| critical_4.26 | 4.26 | 24 | 102 | 4/4 | 196,608.00 | 17.50 | 8,541,640.50 | 0.9594 | 1.9445 | 1.4322 | 1.96x |

## 4. Mechanism 3: Catalytic FIPS 180-4 SHA-256 Verifier & Kill Controls

- **Tape**: 4,096 bytes initialized by SplitMix64 (`seed = 0x517cc1b727220a95`).
- **Bit-Exact SHA-256**: `f1480e01b4f9a022dbdbfe3d63a1f925b9168c1a136767c0f36e8cd7d79b0113` (C99 FIPS 180-4 == Python `hashlib.sha256`).
- **Normal Run**: `rc = 0`, `tape_restored = true`, `mech1_witness_verified = true` (`witness = 20402`), `mech2_parity_verified = true`.
- **Kill Control 1 (`--kill-corrupt-tape`)**: `rc = 2`, `tape_restored = false`, detected digest mismatch.
- **Kill Control 2 (`--kill-skip-uncompute`)**: `rc = 3`, `tape_restored = false`, detected digest mismatch.

## 5. Remaining Gap to Breaking Weak ETH

Output-free `n/3`-split tensor contraction constructively eliminates the `Omega(2^n)` output-materialization wall whenever a circuit admits a low-rank (`M = 2^{o(n)}`) sum-of-products representation, driving `c_zero_test` below `0.50` toward `1/3 + o(1)`. However, breaking Weak ETH (`2^{o(n)}` for general 3-SAT) requires compressing the `m = 4.26n` clause product `prod_{c=1}^m (1 - C_c(x))` into a subexponential-rank (`chi(n) = 2^{o(n)}`) tensor network or polynomial over `GF(p)`. Random critical 3-SAT primal graphs are expanders with treewidth `Omega(n)`, forcing exact variable-elimination bond dimension `chi(n) = 2^{Omega(n)}`. Closing the gap to Weak ETH requires a non-local algebraic compression that collapses expander-graph bond dimension below `2^{eps * n}` without losing exact zero-testing soundness.
