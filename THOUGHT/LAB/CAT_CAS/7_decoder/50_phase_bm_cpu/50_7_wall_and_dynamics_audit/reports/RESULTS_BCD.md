# Experiments B, C, D: results

All three were pre-registered in `PREREGISTRATION_ABCDE.md` before running.

## B. Coupling-point replication

**Pre-registered design.** Extremes only, `k` the controlled axis, 20 seeds, `T = 600`,
`h = 0.002`, random init. Every cell: edges `= n`, rank `= n-1`, exactly 2 solutions,
2-core `= L`.

| n | L | k | edges | rank | core | solved | p | 95% CI | Fisher vs k=48 |
|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| 128 | 96 | 1 | 128 | 127 | 96 | 20/20 | 1.00 | [0.84, 1.00] | **p < 0.0001** |
| 128 | 96 | 48 | 128 | 127 | 96 | 5/20 | 0.25 | [0.11, 0.47] | - |
| 256 | 160 | 1 | 256 | 255 | 160 | 20/20 | 1.00 | [0.84, 1.00] | **p < 0.0001** |
| 256 | 160 | 48 | 256 | 255 | 160 | 1/20 | 0.05 | [0.01, 0.24] | - |

**Decision applied: both cells replicate at `p(k=1) > p(k=48)` with Fisher `p < 0.05`.**
The regularity is replicated. Against the pre-registered rule this is the strongest of the
three outcomes.

Effect size: `1.00 vs 0.25` at the first new cell and `1.00 vs 0.05` at the second.

## C. Horizon extension of the min-smoothed cell

**Pre-registered design.** `fix2` (softmin, `tau = 0.05`), `T = 2000` (10^6 steps), 15
**random** inits, violation logged at `T = 0, 500, 1000, 1500, 2000`.

```text
solved                0/15
final violation       mean 0.8008, sd 0.0276, range [0.7133, 0.8193]
change from T=0       positive for all 15 seeds, +0.209 to +0.314
```

Every seed's violation **rises** from `0.5045` to about `0.80` and stays there. There is no
descent toward `0.5`, let alone toward `0`.

**Decision applied.** The pre-registered rule covered three cases: any solve (horizon-bound),
mean trend negative (a floor), or trend indistinguishable from zero (undetermined). The
observed trend is **positive**, which is none of the three, so it is recorded as a
deviation: the violation climbs to a plateau at `0.80` and does not return. The reachability
statement is therefore not rescued by a longer horizon, and the plateau is above the initial
value rather than below it.

This also supersedes the earlier `T = 6000` run, which used the deterministic shipped
initial vector and was therefore a single trajectory. The conclusion is the same and now
has 15 independent seeds.

## D. Hidden-bit leak test

**Pre-registered design.** Instance `n = 128`, `L = 80`, `k = 1` (solving known to succeed
here), 128 edges, rank 127, exactly 2 solutions. A hidden bit `b` designates one witness as
correct and enters no input.

```text
chains reaching a witness     184/200
at acceptance                 all-True 184, all-False 0, mixed 0
P(found == b-designated)      94/184 = 0.5109
95% Wilson interval           [0.439, 0.582]
contains 1/2                  yes
```

**Decision applied.** The interval contains `1/2`, so the leak test passes.

**Honest limits of this test.** It is a null by construction: with a fold-even hidden bit,
Proposition 2 forces `1/2` and no run can produce anything else. Its only power is to catch
an implementation leak -- for instance if `b` had reached the initial condition, the instance
seed, or the acceptance test. None of those happened.

Also note that the `all-True 184, all-False 0` split is an artifact of the canonicalisation,
which forces coordinate 0 to `True`; it does not mean the solver prefers one witness. The
canonical form is what the test needs and the split carries no information.

**A bug found and fixed in the first attempt.** The first run recorded the sign pattern at
the *end* of the trajectory rather than at the moment of acceptance, so 27 chains that hit a
witness and then left it were classified as "mixed". Recording at acceptance gives 0 mixed,
which is the correct result for a 2-solution instance. The corrected run is the one reported.

## Reproduction

```text
E_B_coupling_replication.py   E_B_coupling_replication.json
E_C_horizon.py                E_C_horizon.json
E_D_hidden_bit.py             E_D_hidden_bit.json
```
