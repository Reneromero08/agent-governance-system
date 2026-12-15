# OP57 selected feedback

The N571 input has not changed. The independent row check and both original perturbation traces still run. The new [guest recurrence](../v11_modular_core/plugin_factored_neural_patch.c) uses input row zero once. From then on, both the dense and rank-six paths consume the last **selected** vector. One unequal word selects the entire dense row. The guest recovers each selected value from the work tape, checks it against the dense value, restores the borrowed word and seals the row before the next step. An out-of-range signed 32-bit result refuses the operation.

The [host verifier](../unite_4pillars_grand_v15_1.py) independently advances the dense recurrence. In `guarded_feedback`, bit zero of `dense_fallback_mask` is the first step. `factored_step_sha256` hashes proposals made from the previously selected input. `selected_step_sha256` hashes each selected row. `selected_sha256` covers all four selected rows in order. A row is 32 little-endian signed 32-bit Q12 words. `first_step_flip.feedback.step_sha256[0]` still hashes the unguarded trajectory.

| Probe | Independent fallback mask | Guarded fallback mask | Unguarded coordinate 7 | Selected coordinate 7 |
| --- | ---: | ---: | --- | --- |
| A exposed | 0 | 0 | 0, 0, 0, 0 | 0, 0, 0, 0 |
| B exposed | 1 | 15 | 0, 0, 0, 0 | **790, 152, 29, 6** |
| C exposed | 1 | 15 | 0, 0, 0, 0 | 768, 144, 27, 5 |

The [15-boot test](guarded_feedback.py) independently computes every word with Python integers. These coordinates are inferred from the full guest row hashes. The coupled case sends the omitted direction back into the retained factor subspace. It requires fallback at steps one and four only (mask 9). Both routers preserve the results on a populated bus, and reject overflow before the next node. Six altered receipt fields are checked for each of seven inputs. The [focused receipt](guarded_feedback_receipt.json) records the hashes and inputs.

The [222-boot suite](regression.py) also passed. Its [new receipt](guarded_regression_receipt.json) supersedes the revision 2 reference for this build. All prior OP57 scientific fields agree. The new guard costs four additional dense and four additional factored projections per call. This is a correctness result on arithmetic fixtures. It establishes no Qwen result or speedup.

The [V16 performance experiments](../v16/README.md) use this build as the guarded control and retain revision 2 for comparison.

## Replay

Use the managed Scratch and repository Python environment from [the earlier instructions](HARDENING.md#replay-from-the-lab-root). Run each script with the same settings in its own fresh allocation. The focused test writes `v151_*/guarded_feedback.json`. Compare it with `guarded_feedback_receipt.json`. The full suite writes `v151_*/regression.json`. Compare it with `guarded_regression_receipt.json`.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify selected recurrence independently of raw sensitivity
BRANCH_STATUS: OPEN
carrier: catalytic_tape
geometry: 4096 dirty words, 32 signed coordinates per iteration
tape-native loop: borrow, project, select, recover, undo, check and feed forward
repro: python -B -W error audit_v15_1/guarded_feedback.py with managed TMPDIR
hardware dependency: none beyond QEMU/KVM
```
