# Marquetry · Questions that change decisions can still cost more

FRAME: readout
OFF-FRAME: exact price of missing joint information in archived banks
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_marquetry.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, separate decision necessity from failure to certify
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software evidence on fixed aggregate records

Research-Gate: diagnostic decision and proof audits for compass-counterfactual/061

[Registered test](MARQUETRY_TEST.md) · [Frozen plan](../../../../_research/gates/compass-counterfactual/061.plan.json) · [Decision](../../../../_research/gates/compass-counterfactual/061.result.json) · [Scores](marquetry_pairs.json) · [Bank ledger](marquetry_ledger.json) · [Sealed evidence](marquetry.holo)

**STOP_LOCAL_TUNING.** The Compass selected observations that could change even a fully redesigned predictor. It spent 44 extra scans across the two families. The registered certificate makes a win impossible on these banks. Changing the ranking cannot fix that.

## What changed after [Filament](filament.md)

Earlier, a cold rewrite erased the apparent need to choose between two experiments. This time we challenged each selected scan **before** its reply. The challenger had to find two possible populations consistent with everything already observed. Even with separately refitted probabilities, no single three-read tree could be optimal on both. We let the challenger redesign every read, including the first.

Each bank holds 14,560 disjoint nine-bit records. Predict bit nine from up to three adaptive reads among the first eight. Minimize mean squared error on that bank. We froze 16 banks per family at Git 2629fbffd, using distinct prefixes outside the previous manifest. Code came from AGENTS Python and prose from CAT_CAS Markdown. This measures acquisition on fresh populations. It makes no claim about text comprehension or forecasting future files.

The first eight scans recover the input histogram and all positive outcome counts through pairs. Each further scan reads i and then j on zero or k on one. The four address tables disclose every triple containing ij or ik. The controller ranks scans by how much unresolved cheaper predictors could improve on the current feasible price. It recalculates after each answer. We supplied the measurement language, ranking algorithm and proof machinery. A separate optimizer generates hypothetical populations for verification only. Its answers never choose a scan.

## Decision evidence

For populations A and B, write P(A,T) for total squared error on tree T after fitting its leaves on A. The decision gap is

```
min_T [P(A,T) + P(B,T)] − min_T P(A,T) − min_T P(B,T).
```

A positive value means the optimal tree sets are disjoint. Both populations must agree on the retained observations and differ on a triple exposed by this purchase. Their conditional positive masses may be rational. Neither has to be the realized archive. A link also requires an earlier hypothetical reply that would change the subsequent scan, and a new conflict that survives giving away that entire alternate scan. Each step has its own pair of witnesses.

| Family | Strict gaps | Inexact reconstruction | No strict gap | Max depth 1 / 2 / 3 |
|---|---:|---:|---:|---:|
| Code | 86 / 121 | 20 | 15 | 8 / 7 / 1 |
| Prose | 96 / 115 | 15 | 4 | 10 / 6 / 0 |

Fourteen banks reached two linked decisions. In zero-based code bank 12 the selected sequence included these three. Gaps are millionths of mean squared error averaged across the two hypothetical populations.

| Scan | Focus bits | Observed positives | Alternate scan granted | Gap |
|---|---|---:|---|---:|
| (0,2,4) | 0,4,5 | 786 | — | 1,101.53 |
| (0,1,5) | 0,5,6 | 675 | (1,0,4) | 615.77 |
| (3,6,7) | 0,3,6 | 982 | (3,1,7) | 704.99 |

The result establishes a consequential distinction available to a selected experiment. Other experiments can expose it too. Every scan was expressible at the start. **No autonomous language expansion is established.**

## Competitive result

All arms returned exactly optimal predictors on every bank. Independent replay from the retained data, raw-record grading and outcome complementation gave zero discrepancies. The target required eight fewer scans than the best comparator in each family and at least one linked pair per family. Only the linking requirement passed among those two.

| Family | Live | Direct | Greedy coverage | Fixed | Extra live scans | Paired two-SE sensitivity |
|---|---:|---:|---:|---:|---:|---:|
| Code | 249 | 266 | 240 | 224 | 25 | 4.099 |
| Prose | 243 | 276 | 240 | 224 | 19 | 3.225 |

Totals include 128 calibration and inventory scans per arm per family. Live touched 3,625,440 and 3,538,080 records and returned 53,504 and 51,968 bytes. Fixed used 3,261,440 visits and 47,104 bytes each. Fixed won on every bank. The sensitivities describe these finite paired samples.

The initial run took 147.81 s wall, 149.39 s CPU and 600,580 KiB peak RSS. Live with prospective audits took 72.59 s, direct 2.37 s, coverage 1.93 s and fixed 1.73 s. Post-seal grading and verification took 68.73 s. Separate replay took 145.74 s. No runtime advantage.

## Why six is exact under the registered stopping rule

[Proof plan](MARQUETRY_BOUND.md) · [Search](marquetry_bound.py) · [Results](marquetry_bound.json) · [Direct omission test](marquetry_omissions.py)

Each unknown triple gets an interval from nonnegative cell counts. Refitted split loss is concave in that count, so the optimistic price is at an endpoint. For each of the 56 triples in each bank, grant all other triples. In **1,792 of 1,792** omissions, the optimistic price was strictly below the true optimum. Removing further observations can only loosen that bound. The registered stopping test therefore needs every triple. An independent search examined 11,617 edge sets per bank within the two-million cap. A constant-outcome control stopped immediately.

Two incident edges cover at most 6 + 6 − 1 = 11 triples. Five scans cover at most 55. Partition the bits into groups of four and cover all six internal edges in each group with three scans. Every triple has two bits in one group. Six suffice. Even an oracle scheduling the registered controller cannot save a scan.

## What survives enforcing all the observations jointly

[Second proof plan](TENSION_TEST.md) · [Generator](tension.py) · [Bounds](tension_bounds.json) · [Verifier](audit_tension.py) · [Results](tension.json)

The interval test lets incompatible alternatives drive separate prices. We therefore repeated the omissions with joint constraints on the 256 positive masses x, inventory n and all retained moments Ax = b. For any dual vector y, a lower bound on c·x is

```
y·b + sum_i n_i min(0, c_i − (Aᵀy)_i).
```

This follows from 0 ≤ x ≤ n. Reverse c for the other direction. The verifier checks every residual exactly and rejects a deliberately impossible population. Only exactly feasible reconstructed populations can establish conflicts. Of 3,328 bounds per family, 2,896 and 3,061 matched feasible endpoints. Respectively 419 and 256 primal reconstructions failed. Bounds remain valid without sharpness. Generation took about 64 s and solver-free verification about 7 s.

| One triple withheld | Incompatible trees | Forecast conflict only witnessed | Certified from known splits | Common fixed predictor at endpoints | Open |
|---|---:|---:|---:|---:|---:|
| Code | 564 | 31 | 4 | 1 | 296 |
| Prose | 629 | 5 | 34 | 53 | 175 |

A common predictor with shared forecasts has minimum summed price twice the optimal price under the mean law. With one unknown moment, equality with the two independent minima at the interval endpoints proves sufficiency throughout. The loss of each fixed predictor is affine in that moment. Another certificate closes the gap using known splits alone. Together they establish **92 counterexamples** to treating every certificate failure as a necessary measurement. There are 471 unresolved omissions.

Removing any **one complete scan** from the six fixed probes left incompatible optimal trees in **192 of 192** cases, with calibration and all other scans retained. This proves each purchase essential within that schedule under the stated uncertainty model. It leaves open whether a different five-scan design could succeed under stronger joint reasoning.

## Replay

Run beside this report. The last check uses stored certificates without invoking the optimizer. The two proof audits reuse the sealed packet and do not reopen the registered trial.

```bash
python_bin="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$python_bin" -B -W error audit_marquetry.py check
"$python_bin" -B -W error marquetry_bound.py check
"$python_bin" -B -W error marquetry_omissions.py
"$python_bin" -B -W error audit_tension.py check
```
