# A certificate combining the two failed-cancellation requirements

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide joint equality of two infinite angular gases at a common complex argument
OFF-FRAME: occupied full-level Gaussian windows, normalized Hecke branches, supplied angular laws and reciprocal root bounds

Research-Gate: diagnostic proof after a failed single endpoint, using only the three fixed bounds. No optimization.

The [frozen comparison](joint.json) at 9 alone fails to isolate 5. Keep that failure. Use the same inequalities together. Let Z₄,Z₈ be the two Euler log differences, M=5^(σ/2) max(|Z₄|,|Z₈|). For each mode n=qᵏ the two angular coefficients share a common phase. Write its direction (1,u), u=2 cos(4kθ_q). The linear functional

    Pᵣ = (Z₈ − r Z₄)/(1+|r|)

has modulus at most max(|Z₄|,|Z₈|). The norm-17 and norm-13 normals are r=322/289 and r=−238/169 respectively. Only the fundamental of the unwanted prime is erased. Its higher powers are paid for.

Divide the projected absolute contributions at σ=9 by 13^(−9/2) for the first projection and 5^(−9/2) for the second. The following outward constants are to be independently checked from the original tables.

| Cancel | Main term | Lower bound | All others, upper bound |
|---|---|---:|---:|
| 17 | 13 | 2.94 | 2.62 |
| 13 | 5 | .01535 | .01555 |

For σ≥9 set x=(5/13)^((σ−9)/2). After multiplying by 5^(σ/2), every contribution is nonincreasing in σ and everything except 5 is suppressed by at least the factor x. With k=(5/13)^(9/2) this implies

    M ≥ k(2.94 x − 2.62) ≥ .0398 x − .0356,
    M ≥ .01535 − .01555 x.

Multiply the first inequality by 1555 and the second by 3980. The unknown x cancels. These constraints imply M>1/1000 uniformly, including the gap left by the individual tests. No interpolation of sampled phases is involved.

For 4.5≤σ≤9 keep the first projection scaled by 13^(σ/2). The exact absolute sum except for 13 is convex as a sum of nonnegative exponentials. At 4.5 check an upper bound 2.62 as well. The lead does not change. Hence M≥(2.94−2.62) k>1/1000.

**Counterexample to overgeneralization.** Two independent instruments at arbitrary phases or frequencies do not satisfy the vector formula. Duplicating the first order makes every slope one and its normal annihilates the whole signal. The two single-order collision proofs still hold.

Carrier: software_orbit
Geometry: shared prime phases and linear projection of two angular log contrasts
Tape-native loop: derive prime directions, eliminate one contribution, certify the remaining gap against infinite tails
Repro: bash replay.sh
Hardware dependency: none
