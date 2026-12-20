MOONSHOT_BRANCH: c_wall_4_weak_eth
CORE_TARGET: Break the PPSZ 1.307 branching base (b_eff < 1.307) with 100% exact SAT/UNSAT parity on unplanted general random critical 3-SAT (m/n = 4.26) across n = 16, 20, 24, 28, 32 via Survey-Propagation (1-RSB) decimation + F_2 algebraic linearization / degree-2 Macaulay/Groebner hybrid
BRANCH_STATUS: OPEN
Research-Gate: diagnostic research audit only

# C-Wall 4 Attack Report: Survey-Propagation (1-RSB) Decimation + F_2 Algebraic Linearization / Groebner Hybrid on Critical Random 3-SAT

## Crossing Target and Verdict

- Explicit crossing target: achieve `b_eff = ops^(1/n) < 1.307` with `100%` exact SAT/UNSAT parity (versus complete exact DPLL) on unplanted general random critical 3-SAT (`m/n = 4.26`) at `n = 28..32`, with honest accounting of all Survey-Propagation (SP) message-passing, `F_2` Gaussian/Macaulay, and DPLL operations.
- Verdict: `crossing_achieved = false`. `BRANCH_STATUS: OPEN`.
- Parity check: `40/40` exact SAT/UNSAT agreement across Pillar 1 (`pillar1_survey_prop_dpll_3sat.c`), Pillar 2 (`pillar2_sp_f2_groebner_hybrid_3sat.c`), and exact DPLL baseline (`19` SAT, `21` UNSAT). All `19/19` SAT witnesses verified independently.
- Integrity check: Pillar 3 (`pillar3_sp_groebner_sha256_verifier.c`) verified all `40/40` decisions, `19/19` SAT witnesses, and a `4096`-byte catalytic tape digest (`77aad9d0d8da4fee443331100f7635f0d4999e1d829c47a1e7b1f4f23d173a54`), matching Python `hashlib.sha256` bit-for-bit. Kill controls exited with `rc=2` (`--kill-sat`) and `rc=3` (`--kill-tape`).

## Instance Suite and Methodology

- Suite: `40` deterministic unplanted general random critical 3-SAT instances (`m = floor(4.26 * n + 0.5)`), `8` instances per `n` for `n in {16, 20, 24, 28, 32}` (`m in {68, 85, 102, 119, 136}`).
- PRNG: SplitMix64 seeded by `0x5341545f53504731 ^ (n << 16) ^ idx`; each clause samples 3 distinct variables uniformly without replacement and 3 independent uniform signs.
- Compiler: `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`.
- SP engine: damped Mezard-Zecchina 1-RSB warning-propagation updates (`SP_MAX_ITER = 120`, `SP_EPS = 1e-4`, `SP_DAMP = 0.5`, paramagnetic threshold `max_i |W_i^+ - W_i^-| < 1e-3`). Every inner edge update and marginal pass is counted honestly in `sp_ops`.
- `F_2` / Macaulay engine: extracts exact `2-XOR` pairs and `3-XOR` 4-clause parity blocks, builds a degree-2 Macaulay matrix over `F_2` (`1`, `x_i`, `x_i x_j`) from linear rows plus all active binary clauses `(1 - l_0)(1 - l_1) = 0 (mod 2)`, and performs reverse-column Gaussian elimination over `F_2` to surface newly deduced linear equations or `1 = 0` contradictions.
- Exact baseline and fallback: unit propagation + two-sided Jeroslow-Wang DPLL. Whenever SP decimation hits a paramagnetic fixed point, non-convergence, or conflict, the solver falls back to exact DPLL (after root `F_2` + Macaulay reduction in Pillar 2) so `40/40` exact parity is preserved.

## Pillar 1 Results: SP (1-RSB) Decimation + Exact DPLL

Totals: `parity = 40/40`, `sat = 19`, `unsat = 21`, `sp_conv = 22/40`, `sp_paramag = 9/40`, `sp_direct_sat = 19/19`.

| n | m | SAT | UNSAT | Parity | SP Conv Rate | Paramag Rate | Avg Decim Frac | DPLL Avg Ops | DPLL b_eff | SP Avg Ops | SP+DPLL Avg Ops | SP+DPLL b_eff | Beats 1.307? |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 16 | 68 | 4 | 4 | 8/8 | 0.6250 | 0.3750 | 0.0625 | 1700.75 | 1.591897 | 599044.12 | 601374.62 | 2.297188 | NO |
| 20 | 85 | 3 | 5 | 8/8 | 0.6250 | 0.2500 | 0.0938 | 2710.25 | 1.484740 | 1157551.00 | 1161475.75 | 2.010252 | NO |
| 24 | 102 | 6 | 2 | 8/8 | 0.6250 | 0.2500 | 0.0365 | 3223.75 | 1.400173 | 1205974.88 | 1209516.25 | 1.792430 | NO |
| 28 | 119 | 3 | 5 | 8/8 | 0.5000 | 0.0000 | 0.0937 | 7090.38 | 1.372536 | 2134668.00 | 2144629.50 | 1.683138 | NO |
| 32 | 136 | 3 | 5 | 8/8 | 0.3750 | 0.2500 | 0.0156 | 8860.12 | 1.328488 | 1475961.25 | 1490931.88 | 1.559267 | NO |

Note: `SP+DPLL Avg Ops` includes both SP message-passing ops, any initial subproblem search ops on the SP-decimated branch, and root exact DPLL fallback ops when SP decimation conflicts or fails to reach SAT directly.

## Pillar 2 Results: SP Decimation + F_2 Linear / Degree-2 Macaulay Hybrid

Totals: `parity = 40/40`, `mac_cert_unsat = 0`.

| n | m | Parity | Avg F_2 Lin Rank | Avg Mac Deg-2 Rows | Avg Mac Deg-2 Rank | Avg Deduced Lin Eqs | Avg Res Density | F_2+Mac Avg Ops | Hybrid Avg Ops | Hybrid b_eff | Beats 1.307? |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 16 | 68 | 8/8 | 0.0000 | 1.1250 | 1.1250 | 0.0000 | 3.5729 | 34.00 | 601408.62 | 2.297196 | NO |
| 20 | 85 | 8/8 | 0.0000 | 4.6250 | 4.5000 | 0.2500 | 3.7127 | 86.88 | 1161493.38 | 2.010254 | NO |
| 24 | 102 | 8/8 | 0.0000 | 2.5000 | 2.5000 | 0.2500 | 4.0770 | 39.00 | 1209482.25 | 1.792428 | NO |
| 28 | 119 | 8/8 | 0.0000 | 4.7500 | 4.7500 | 0.1250 | 3.7971 | 104.62 | 2144555.12 | 1.683136 | NO |
| 32 | 136 | 8/8 | 0.0000 | 1.3750 | 1.3750 | 0.0000 | 4.1786 | 85.00 | 1491016.88 | 1.559270 | NO |

## Pillar 3 Results: Independent FIPS 180-4 SHA-256 Verifier and Kill Controls

- Verified parity: `40/40`
- Verified SAT witnesses: `19/19`
- Catalytic tape size: `4096` bytes
- SHA-256 digest: `77aad9d0d8da4fee443331100f7635f0d4999e1d829c47a1e7b1f4f23d173a54`
- Python `hashlib.sha256` match: `true`
- Kill control `--kill-sat`: `rc=2`
- Kill control `--kill-tape`: `rc=3`

## Exact Mathematical Obstruction

At `n = 28..32` on unplanted general random critical 3-SAT (`m/n = 4.26`), the crossing target `b_eff < 1.307` is blocked by three compounding obstructions:

1. **SP convergence collapse and paramagnetic fixed point on finite-`n` short-cycle graphs:** Initial SP convergence falls from `0.6250` (`n = 16, 20, 24`) to `0.5000` (`n = 28`) and `0.3750` (`n = 32`). Across the suite, `9/40` (`22.5%`) instances converge to a paramagnetic fixed point (`max_i |W_i^+ - W_i^-| < 1e-3`). Consequently, average SP decimation fixes only `0.0156` of variables at `n = 32` (`0.0937` at `n = 28`) before handing off to exact search.
2. **Vanishing `F_2`-linear and degree-2 Macaulay reduction yield:** Across all `40` unplanted critical instances, exact `F_2`-linear parity rank (`2-XOR` pairs and `3-XOR` 4-clause blocks) is `0.0000` at every `n`. After SP decimation, the residual binary clause count yields only `1.3750` to `4.7500` degree-2 Macaulay rows (`n = 28..32`), producing `0.1250` (`n = 28`) and `0.0000` (`n = 32`) deduced linear equations and `0/21` Macaulay-certified UNSAT instances.
3. **Dense residual nonlinear core and honest op budget:** After SP decimation and `F_2`/Macaulay reduction, the residual clause density remains pinned near criticality (`3.7971` at `n = 28`, `4.1786` at `n = 32`). Honest accounting of SP message-passing cost plus DPLL fallback produces `b_eff = 1.683138` (`n = 28`) and `1.559267` (`n = 32`) in Pillar 1, and `1.683136` (`n = 28`) and `1.559270` (`n = 32`) in Pillar 2 -- well above the `1.307` PPSZ target. Even the standalone exact DPLL baseline sits at `b_eff = 1.372536` (`n = 28`) and `1.328488` (`n = 32`).
