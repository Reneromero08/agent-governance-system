# Experiment A and A2: the sampler is the variable, not the energy

- **Pre-registrations:** `PREREGISTRATION_ABCDE.md` (A), committed `a7e010e57`;
  `PREREGISTRATION_A2.md`, committed before A2 ran
- **Verdict:** A returned "both fail" and withdrew the energy claim. A2 then showed
  both energies succeed under a sign-flip proposal, with the sampler effect five
  orders of magnitude stronger than any energy effect.

## 1. Design (common to A and A2)

```text
state space    v in [-1, 1]^128, continuous
sampler        systematic-scan single-site Metropolis, common random numbers
energy 1       E_clause(v) = sum_j 0.5 * min_k (1 - sign_jk v_ijk)
energy 2       E_pair(v)   = sum_edges (1 - v_i v_j)/2
both           minimised exactly at v = all +1 and all -1, energy 0 on both
verified       brute force at n = 8: 2 of 256 corners accepted, energy exactly 0
chains         200, 5000 sweeps, T in {0.05, 0.1, 0.2, 0.4}
```

A used Gaussian proposals with `sd = 0.3`. A2 replaced the proposal with a half sign-flip
half Gaussian, per `PREREGISTRATION_A2.md`.

## 2. A: both arms fail

| energy | T | reached | p | 95% CI | median sweep |
|---|---:|---|---:|---|---:|
| clause | 0.05 | 3/200 | 0.015 | [0.00, 0.03] | 2865 |
| clause | 0.10 | 9/200 | 0.045 | [0.02, 0.07] | 3754 |
| clause | 0.20 | 5/200 | 0.025 | [0.00, 0.05] | 3543 |
| clause | 0.40 | 0/200 | 0.000 | [0.00, 0.00] | - |
| pair | 0.05 | 7/200 | 0.035 | [0.01, 0.06] | 3372 |
| pair | 0.10 | 14/200 | 0.070 | [0.03, 0.11] | 3311 |
| pair | 0.20 | 8/200 | 0.040 | [0.01, 0.07] | 3225 |
| pair | 0.40 | 0/200 | 0.000 | [0.00, 0.00] | - |

Fisher, clause versus pair: `T=0.05 p=0.34`, `T=0.10 p=0.39`, `T=0.20 p=0.57`. No
difference.

**Pre-registered decision: "both fail -> the sampler is the binding constraint; the energy
claim is withdrawn."** Applied.

The cause is visible in the harness: a Gaussian proposal of size `0.3` on `[-1,1]` cannot
change the sign of a coordinate whose magnitude exceeds `0.3`. Sign changes therefore need
a multi-step random walk, and the energetic cost forbids it at these temperatures.

## 3. A2: both arms succeed

| energy | T | reached | p | 95% CI | median sweep | accept rate |
|---|---:|---|---:|---|---:|---:|
| clause | 0.05 | 164/200 | 0.820 | [0.77, 0.87] | 1388 | 0.278 |
| clause | 0.10 | 157/200 | 0.785 | [0.73, 0.84] | 1458 | 0.297 |
| clause | 0.20 | 167/200 | 0.835 | [0.78, 0.89] | 1588 | 0.346 |
| clause | 0.40 | 0/200 | 0.000 | [0.00, 0.00] | - | 0.547 |
| pair | 0.05 | 158/200 | 0.790 | [0.73, 0.85] | 1841 | 0.279 |
| pair | 0.10 | 160/200 | 0.800 | [0.74, 0.86] | 1797 | 0.298 |
| pair | 0.20 | 147/200 | 0.735 | [0.67, 0.80] | 2086 | 0.362 |
| pair | 0.40 | 0/200 | 0.000 | [0.00, 0.00] | - | 0.608 |

Fisher, clause versus pair: `T=0.05 p=0.53`, `T=0.10 p=0.81`, `T=0.20 p=0.020` with
**clause ahead**. The one nominal difference goes opposite to the prediction that the
pairwise energy should be the better one, so it is not evidence for the energy hypothesis.

**Pre-registered decision: "both energies succeed, rates comparable -> the sampler was the
constraint; the energy is not the variable."** Applied.

## 4. The size of the two effects

```text
energy effect, A      clause vs pair   p = 0.34, 0.39, 0.57     no difference
energy effect, A2     clause vs pair   p = 0.53, 0.81, 0.020    no consistent difference
sampler effect        A vs A2, same energy
                      T=0.05   3/200 -> 164/200   Fisher p = 3.9e-71
                      T=0.10   9/200 -> 157/200   Fisher p = 8.5e-58
                      T=0.20   5/200 -> 167/200   Fisher p = 1.5e-70
```

The update rule dominates by roughly seventy orders of magnitude in Fisher `p`, and the
energy shows nothing.

## 5. What this withdraws

`THE_WALL_report.md` Section 6.5 asserted:

> the obstruction is a property of the energy function, not of the instance, not of
> locality, and not of determinism

**Withdrawn.** The correct statement is: the obstruction is a property of the **update
rule**. Block Gibbs succeeds not because the Ising energy is better shaped, but because a
block update can flip a coordinated set of coordinates at once. A single-site Metropolis
sampler with sign-flip proposals achieves `0.74 - 0.84` on *either* energy, including the
clause energy the flow uses.

## 6. Why this is the most consequential result in the line

It converts the dynamical obstruction from "the energy landscape is wrong, choose a
different objective" to "the update cannot cross zero, change the update". The second is a
code defect. It also explains the earlier block-Gibbs contrast without invoking landscape
shape at all, which is the simpler explanation and the one that survives the control.

It does **not** say the clause flow can be repaired by adding sign flips to the ODE: a
gradient flow has no proposal distribution and no accept step. What it says is that the
capability is present in the energy and absent in the dynamics, and the missing ingredient
is a move type, not an objective.

## 7. Reproduction

```text
E_A_energy_ablation.py    A;  E_A_energy_ablation.json
E_A2_signflip.py          A2; E_A2_signflip.json
brute-force energy check  inline; n=8, 2 of 256 corners accepted, energy 0 at both
```
