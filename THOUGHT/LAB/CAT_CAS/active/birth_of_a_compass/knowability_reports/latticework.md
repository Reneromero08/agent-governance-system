# What the Compass could measure after hearing an answer

FRAME: readout
OFF-FRAME: prediction from distributed aggregate measurements of archived bits
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_latticework.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use the consequences of an invented measurement to construct another
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with anonymous data sources

Research-Gate: diagnostic linked-access and failed selector comparison for compass-counterfactual/060

[Plan](LATTICEWORK_TEST.md) · [Decision](../../../../_research/gates/compass-counterfactual/060.result.json) · [Programs and observations](latticework.holo) · [Witnesses](latticework_ledger.json) · [Paired scores](latticework_pairs.json)

**STOP_LOCAL_TUNING on the two-source selector.** An observation changed the next experiment, which exposed a correlation hidden even from the experiment the learner would have built after a different answer. The registered test found at least two consecutive links on 29 of 32 panels. A simpler pooled rule had lower mean error on both families and also built linked experiments. The shared compiler is the interesting part of the result.

## What made the difference

In [Damask](damask.md), the response law was already known. Every revision could be computed from that law alone. Here the learner starts without a response law. It always faces the same 7,708 training records. Each has sixteen binary attributes and one outcome. The only reading gives separate counts of each attribute with the outcome at each current address, in two groups of files. No individual row or joint attribute table enters the learner.

The Compass decides which attribute each address should read and where to route each branch. The resulting sixteen addresses determine the experiment it can perform on the same records. A forecast error associated with two attributes together can become visible at a new address even if it was invisible in every previous count. This is a software measurement of an archive. The system can regenerate the program from the log, but the log can lack the information needed to predict what the program will measure.

I supplied the address instruction, the cost of errors, the rule for choosing splits, an optimal pooling algorithm for a given set of splits, and eight updates. The learner supplied every actual split and destination from the measurements, with the same rule throughout. There were no stage-specific tasks or human choices between measurements. Cold recompilation recovered all instructions and forecasts. The learner did not invent its own search rule.

## One chain after all sixteen addresses were full

On Lean panel 7, numbered from zero, the program reached sixteen occupied addresses at the fourth update. It stayed at sixteen for the rest of the run. The verifier found four consecutive links. Each row below changes a different set of outcome bits on a copy of the actual training bank. Every earlier reading remains exact.

| Reading | Outcomes changed | Changed count entries | Distinct pairs of live and alternate next addresses |
|---|---:|---:|---:|
| 4 | 36 | 80 | 19 |
| 5 | 8 | 40 | 19 |
| 6 | 4 | 16 | 18 |
| 7 | 4 | 8 | 17 |

A rename of sixteen addresses could give only sixteen ordered pairs. At the last step even the selected attribute indices were identical. The change to the routing alone created a different experiment.

The last witness uses rows 1148, 1476, 1292 and 1156. Their inputs vary only in coordinates 2 and 15. On the original rows the outcomes in that order are 0, 1, 1, 0. Flipping all four keeps each individual attribute's outcome counts unchanged. These rows share the same training shard, all earlier addresses, and the address that would have resulted from the preceding alternate response. All those earlier measurements can be handed to an arbitrarily powerful decoder. They agree in the two worlds. At the actual seventh reading the rows instead have addresses 2, 3, 2, 3, and the outcome association with coordinate 15 becomes visible.

This argument works for any binary record bank containing such a switch. The alternatives need only be valid binary data. They may fail a source-language syntax check. Each link compares two possible banks along the actual trajectory. The four changes do not form one accumulating alternate history. The test excludes a decoder of the retained evidence and the particular counterfactual experiment. A different fresh experiment may also expose the correlation. The test does not require that each changed measurement improves prediction.

## Transfer and cost

Each family uses 16 disjoint panels with four training files and four unseen files each. All 256 selected prefixes are distinct. Training on one panel conveys no program to the next. This tests the same rule across families and fitted programs on new files within a family. Related source templates may still occur. The outcome is the last bit of each disjoint 17-bit block. No semantic understanding is implied.

| Predictor | Python Brier × 1,000,000 | Lean Brier × 1,000,000 | Reads per training panel |
|---|---:|---:|---:|
| Two-source Compass | 180,620 | 185,622 | 9 |
| **Pooled Compass** | **180,117** | **185,253** | 9 |
| First four pooled updates | 193,105 | 191,055 | 5 |
| One shared attribute per layer | 184,416 | 188,497 | 9 |
| Last four bits | 234,687 | 237,553 | 5 |
| Constant | 244,247 | 242,770 | 1 |
| Privileged full context | 168,575 | 185,415 | Raw bank |

Lower is better. The live rule needed to save 500 in each column. It lost 503 and 369 on the rounded means, winning 5/16 and 8/16 comparisons with the pooled rule. Two paired standard errors were 1,315 and 1,398. These are finite outcomes with no reliable population ordering. All state reversal controls passed. Both recursive rules beat the four-layer tree on all 32 panels in a retrospective count. That comparison also gives them four extra bits read per record and four extra training passes. It cannot isolate the value of feedback.

Per family the live controller paid for 144 measurements, 1,109,952 training record visits and 123,328 predictions. Each measurement transmitted 2,048 unsigned two-byte counts through the restored tape, totaling 589,824 bytes per family before compression. Each eight-layer program can be packed into 192 bytes plus sixteen probabilities. This excludes the local records, four-bit addresses, controller, tables during fitting, clock, and verification. The full-context reference sees every row and has 65,536 forecast slots. The joint six-arm run took 2.60 seconds through sealing, 2.84 for scoring and cold checks, and 4.69 for interventions. Total wall time 10.13 seconds, CPU 10.72 seconds, peak RSS 600,580 KiB. Separate replay and retrospective analysis are extra.

## Retrospective attribution on the sealed trajectories

The [second audit](latticework_proof.py) used the same switch test on the pooled compiler. It then granted each decoder every address its competitor had used across **all nine readings**, further conditioning the switches on those entire histories. The populations, programs and scored forecasts stayed fixed.

| Verified depth at least two | Python | Lean | Maximum observed depth |
|---|---:|---:|---:|
| Two-source alone | 14/16 | 15/16 | 4 |
| Pooled alone | 14/16 | 14/16 | 5 |
| Two-source after granting pooled history | 1/16 | 1/16 | 2 |
| Pooled after granting two-source history | 2/16 | 2/16 | 3 |

Some new measurements remained inaccessible even with every reading of the competitor. A missing switch cannot prove equivalence. The bounded search uses one-bit edges, at most sixteen proposals per attempted link, and the first successful continuation. Extra conditioning makes the witness harder to find.

The stronger research question now is whether the learner can predict **before purchase** which ambiguity will change its eventual decision. Different measurements can be real and still lead to comparable error. A useful next test should require a consequence that the best cold plan and an equal-cost fixed schedule cannot obtain. Another split heuristic on these files would leave that question open.

## Reproduce

Plan `20c5965d0`, implementation `7509234cb`. [Compiler](latticework.py) · [Acquisition](audit_latticework.py) · [Intervention verifier](verify_latticework.py). The replay matched the packet, ledger and scores byte for byte. Run beside this report with the pinned Git objects available.

```sh
../../../../../../.venv-linux/bin/python -B -W error audit_latticework.py check
../../../../../../.venv-linux/bin/python -B -W error latticework_proof.py
```
