# Parallax · three linked probes, one round of information

FRAME: readout
OFF-FRAME: power-only calibration of a terminal weight edit on isolated NativeEigenCore instances
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_parallax.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, make an experiment admissible by eliminating a physically realizable alternative
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated exposure limit on random models with an exact service archive

Research-Gate: diagnostic transfer and post-score theorem for compass-counterfactual/074. STOP_LOCAL_TUNING.

[Protocol](PARALLAX_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/074.plan.json) · [Program](parallax.holo) · [Commands](parallax_decisions.json) · [Native witnesses](parallax_test.json) · [Scores](parallax_pairs.json)

**The Compass made a later experiment safe by learning from an earlier one.** Four of sixteen installations had chains of three probes with physical counterexamples for each link. A controller constrained to the original safe set solved the same tasks in 54 probes against 55 for the learner. All the information could also be obtained in one parallel batch at greater cost.

## One concrete chain

Concat 76100 started with 128 possible complex response rows after 15 service readings. Each subsequent measurement reported one of eight bins. Normalized power above 0.25 was forbidden during calibration.

| Probe | Remaining rows | Actual power | What an alternative model demonstrated |
|---|---:|---:|---|
| 1 | 128 → 21 | 0.09068 | Without this answer, probe 2 could have produced 0.26424. |
| 2 | 21 → 2 | 0.16174 | Keeping answer 1 and deleting answer 2 admitted power 0.27131 for probe 3. |
| 3 | 2 → 1 | 0.21144 | Keeping answers 1 and 2 left two incompatible final edits. |

For that last pair, absolute response overlap was 0.99735468 or less. No unit write could get both powers above 0.998678. The task required 0.999999999. For unit response rows the sum of their two rank-one projectors has largest eigenvalue one plus their absolute overlap, so their smaller power cannot exceed half that eigenvalue.

Each counterexample used an independently rephased copy of the actual model. Phase changes on value rows were compensated at the merge, including both heads for Born. This preserves unedited outputs and changes how a subsequent edit acts. The checker remeasured service powers, prior bins, the missing bin and the exposure or final conflict on the modified core. It restored all touched tensors. Across 23 probe-to-probe links and 40 probe-to-task links, the largest normalized service discrepancy was below \(9\times10^{-16}\). These tests delete an answer while retaining all other prior evidence and holding actions fixed. A command chosen in response to a missing answer cannot be used as a side channel to infer that answer.

## What was supplied

[Etch](etch.md) gave a terminal complex weight interface. [Opal](opal.md) had induced a power law from 3,625 earlier trials. Its fitted polynomial was regenerated and pinned before use. On each new two-layer NativeEigenCore, the service history supplies single-edit powers and differences against the strongest coordinate. After fixing this pivot's phase the fitted law gives two possibilities per other coordinate. The resulting 128 or 512 candidate rows describe possible responses on one Gaussian input. Their independent phase choices can be realized by value and merge transformations.

I supplied that interface, polynomial inversion, candidate enumeration, the exposure rule, a score counting pairs left together, mutation operators, the stopping rule and the final conjugate write. The [learner](parallax.py) used the same loop at each step. It retained promising complex directions, recombined them and chose amplitudes valid for every surviving row. It received no chain, witness or required order of discoveries. Of its 55 selected directions, 43 came from mutated proposals. That count alone does not establish a benefit from mutation. Direct arithmetic recovered the same surviving branches on all recorded commands. No model was trained on these seeds or permanently altered.

## Frozen result

All four methods attained the power target on all 16 installations. Lower probe counts are better. Each method also used the same 272 initial service readings across the installations.

| Method | Concat probes | Born probes | Total probe directions scored or tried |
|---|---:|---:|---:|
| Adaptive safety and recombination | 27 | 28 | 14,025 |
| Recombination under initial safety | 27 | 27 | 13,770 |
| Fresh random and matched directions | 30 | 28 | 14,791 |
| Analytic coordinate split | 64 | 64 | 128 |

The score awards 15 minus the probe count per successful installation. The required gain was four points in each architecture. Observed gains were zero and −1. The required frequency of depth three was four models per family. Observed counts were three Concat (76100, 76101, 76106) and one Born (76204). Five installations reached depth one and seven reached depth two. The discrete prior was enumerated exhaustively. Computational cost grows exponentially in edit width.

## Why this family has no intrinsic second round

An experiment can be unsafe to repeat at its chosen amplitude while the distinction it measures is available another way. To test this, group worlds by **agreement on every probe already safe for the entire group**. Repeat inside each smaller group. The resulting depth counts necessary rounds of information access with unlimited parallel measurements and a static system. A path in a specific controller's history can be longer. This calculation separates rounds from cost.

**An explicit bypass.** On normalized response row \(h\), let the pivot coefficient be positive real \(p\), and let another coefficient be \(x\pm i y\), with \(y>0\). Apply a command proportional to \(e_p+i e_j\), with squared multiplier \(1/[32(p^2+x^2+y^2)]\). Its power is

\[
\frac{1}{32}\left(1\mp\frac{2py}{p^2+x^2+y^2}\right).
\]

The two results straddle the first threshold. Both are at most 1/16. The norm is legal because the pivot power is at least 1/10. Every multiplier follows from service data alone. The [post-score checker](parallax_proof.py) regenerated the entire analytic schedule without reading a live answer, matched the archived commands exactly and distinguished every candidate within each installation, 5,120 rows in total. The smallest distance to the first threshold was above 0.0051 in bin units. These are enumerated possibilities, not 5,120 new physical runs.

**The wider obstruction.** For any finite set of distinct complex unit response rays, let \(m<1\) be the greatest squared overlap between different rays. Send the conjugate of each ray with squared amplitude \(\tau(3-m)/2\), where \(\tau\) is the first readable threshold. Its own power is above \(\tau\). Every other power is at most \(\tau(1+m)/2<\tau\). All probes are safe from the beginning if the allowed power and squared command norm both reach \(1.5\tau\). The gap can be arbitrarily small as rays approach one another. This argument assumes exact scalable commands, known normalization, a finite candidate set, a stable threshold and unlimited parallel probes. The construction may be expensive. The [Lean file](Parallax.lean) proves the rational margin inequality and the logical separation and collision implications. The complex geometry argument and numerical model checks are separate.

For the next mechanism require **two worlds with incompatible decisions that agree on every initially admissible experiment**, plus another world whose exclusion makes a distinguishing experiment possible. If only the recorded trajectory has a collision, the unrestricted claim fails. This preflight can reject a whole class of future tests before search begins.

## Replay

The plan was frozen in 0892a8a4b, implementation in 96e65dada and results in 0c31de816. [Audit](audit_parallax.py) regenerated all four artifacts byte for byte. Acquisition used 583 native passes including shared setup and the audit used 2,766 more. Measured main routine CPU / elapsed times were 3.865 / 3.960 seconds on acquisition and 3.943 / 4.023 seconds on replay. Peak RSS was 388,120 and 368,716 KiB respectively. Imports and the post-score theorem check are separate. Run beside this report.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
../../../../../../.venv-linux/bin/python -B -W error audit_parallax.py check
../../../../../../.venv-linux/bin/python -B -W error parallax_proof.py
```
