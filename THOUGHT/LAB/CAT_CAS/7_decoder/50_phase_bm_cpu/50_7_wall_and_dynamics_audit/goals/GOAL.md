# Goal: batch A-E deliverables

Seated 2026-11-30. This is the session's objective and its stopping condition.

## Goal

Produce two publication-ready deliverables and one formalizable theorem from the
pre-registered batch A-E (`PREREGISTRATION_ABCDE.md`), with every claim levelled and
none exceeding its evidence.

```text
deliverable 1  methods paper      the falsification protocol, six confound classes,
                                  22 withdrawn claims, matched-null checks
deliverable 2  negative paper     energy ablation, coupling replication, the
                                  three-defect ablation, the Ising contrast
deliverable 3  trichotomy         sample complexity 1 / Theta(N) / infinite indexed by
                                  access model, as a theorem with proof, in a form the
                                  Lean pipeline can take
```

## Definition of done

```text
1  A, B, C, D each run and each reported against its pre-registered decision rule,
   including every experiment that falsifies something
2  E stated and proved, with the falsifier named
3  the two-paper split written, sections assigned
4  THE_WALL_report and ABLATION_RESULT updated; critic clean; committed
5  no claim in either deliverable above its ledger level
```

## What this goal is not

Not "cross the wall." That objective has no definition of done, no falsifier and no
stopping condition, and a goal that cannot be failed cannot be progressed. The 22
withdrawn claims in this record are what an unbounded objective produces.

## Status

| item | state | evidence |
|---|---|---|
| pre-registration | committed | `a7e010e57`, `PREREGISTRATION_ABCDE.md` |
| A energy ablation | **done, claim withdrawn** | `ABLATION_A_RESULT.md` |
| A2 sign-flip follow-up | **done** | `ABLATION_A_RESULT.md` |
| B coupling replication | **done, replicated** | `RESULTS_BCD.md`, p < 0.0001 both cells |
| C horizon extension | **done, deviation recorded** | `RESULTS_BCD.md`, 0/15, violation rises |
| D hidden-bit leak test | **done, passed** | `RESULTS_BCD.md`, 0.511 [0.439, 0.582] |
| E trichotomy | **done, proved** | `E_TRICHOTOMY.md` |
| two-paper split | **done** | `TWO_PAPER_SPLIT.md` |

Goal met: A-D each run and reported against their pre-registered decision rules including
every falsification; E stated and proved with its falsifier named; the two-paper split
written with sections assigned; the reports updated; critic clean; committed.

## Order and estimate

```text
A  ~1 h     highest value: converts the central dynamical claim from inference to a
            controlled comparison
D  ~15 min  cheapest: closes the selection-versus-discrimination leak measurably
B  ~1 h     replication of the single-cell result
C  ~30 min  horizon and independence fix for the softmin cell
E  ~2 h     theory; drafted alongside the runs, no compute
```
