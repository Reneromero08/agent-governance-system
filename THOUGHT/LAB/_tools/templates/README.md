# Start a Lab experiment

Preview six synthetic examples from the Lab root with `python -B -m _tools.lab run templates`.
The preview compiles one Lean identity and prints output hashes without creating files.
These examples test the wiring. They carry no research claim.

| Starting point | Replace for your lane | Verification |
|---|---|---|
| [Measurement](measurement.py) | Ordered [readings](readings.json), pinned input bytes, parameters and metric | Compare all JSON fields, types and order within arrays |
| [Paired](paired.py) | Replace example plan bytes, their independent pin, both arms, controls and costs | Keep every attempted trial and every holdout, even on a stop |
| [Blind](blind.py) | Map each training and test case to its source group before scoring | Check holdout separation, control ties and per-group repairs and regressions |
| [Proof](proof.py) | [Lean source](Identity.lean), SHA-256 and declaration count | Compile pinned bytes and compare full ordered names and axiom lists |
| [Figure](figure.py) | Drawing, scale and labels | Match the complete PNG, including encoder output |
| [HOLO](cartridge.py) | Operator, carrier, coordinates and named source pins | Validate the canonical JSON seal and compare all fields. Binary cartridges need their native audit. |

## Before changing a shared file

Read the board and the active plans for the lane. Run
`python -B -m _tools.lab seals _lib/experiments/__init__.py` with the proposed
paths. This checks named inputs in local `*_ledger.json` seal maps, including
unpublished files visible to Git. A match stops the check even if the bytes
have already changed. Add a separate module and preserve the pinned import.
Other receipts and scalar seals may require their own checks.

`ags-graph audit` includes an architecture summary for the latest indexed
commit. Use `ags-graph audit drift --against COMMIT_ID` to review a range.
It checks new static writers, path edits and numeric helpers. It compares
helper syntax within the changes and against shared libraries. Use
`ags-graph audit helpers` for the broader comparison. Results are leads.
See `--json` for changed or unreadable sources skipped during inspection.

The drift check also compares new definitions with the pinned examples in
[adapter_links.py](../adapter_links.py). Only the function's own name can differ.
Check imported names and the caller's contract before reusing a helper.
Keep the old driver intact when it belongs to a research record.

To start from an existing driver, add `--like` to the preview. For example,

```sh
python -B -m _tools.lab scaffold proof CAT_CAS/example_study \
  --like CAT_CAS/active/birth_of_a_compass/active_inquiry/verify.py
```

This checks a committed Python source without importing it. The suggestions
stay in the preview. The starter files and existing evidence stay independent.
For a reverse lookup use `ags-graph trace _lib/verification/formalgen.py --kind adapter`.
Ask for `theorem_receipt`, `trial_receipt` or `replay_drift` to inspect those
relationships separately. Ordinary traces skip these on-demand reviews.

## Start with the shared libraries

From the Lab root preview a new package with
`python -B -m _tools.lab scaffold measurement CAT_CAS/active/example_study`.
Choose `measurement`, `paired`, `blind`, `proof`, `figure` or `cartridge`. Replace the example path with
your assigned study under an existing parent. Only `--create` writes the new
package. The starter uses the [same replay function](../../_lib/experiments/starter.py)
as the templates. It leaves out result files. Check imports before running.
After adapting and registering a study, use its printed module command and
append `--capture` only for the first recording. Replays compare by default.
A failed partial creation needs inspection before retrying.

Before reusing historical evidence, inspect `ags-graph audit outputs` and
`ags-graph audit results`. For QCAT and CatOS use
`python -B -m _tools.lab run result-checks` for the baseline. A reproduction
can call [compare](../result_replay.py) with an independent computation
returning all measurement parts or the complete versioned manifest.
Keep live proof checks separate. Avoid calling a historical writer in place.

## Adapt the multi-target template manually

1. Create a new module inside the assigned experiment directory. Adapt [run.py](run.py) and the chosen example there. Keep only the targets you support. The figure and cartridge examples reuse the measurement reader. Run from the Lab root with the Lab interpreter.
2. Pin reviewed inputs with `sha256sum`. Replace the synthetic data, parameters and claims. Store model revisions, ordered inputs, seeds and versions when relevant. Keep timing and machine metadata separate from deterministic output. Record the exact source revision and any working edits in the report.
3. For tuning follow the [research gate](../RESEARCH_GATE.md), including the frozen plan and `--before` check. For CAT_CAS use the [mission templates](../../CAT_CAS/templates/EXPERIMENT.json) where required. These examples do not authorize a trial.
4. For a generated module named `lane.study`, first run `python -B -m lane.study.run --capture` to create one new file. Repeat with `python -B -m lane.study.run` to verify it. The generated runner already selects its recipe. The shared examples refuse command-line capture. Missing, changed or redirected evidence must fail.
5. Commit the reviewed inputs, driver, results, report and receipt together within the lane. Keep the originals when adding a later interpretation. For a broadly reusable check, register a fixed target in [the launcher](../lab.py).

## Check imports before a first run

From the Lab root, try `python -E -s -B -m _tools.lab imports _tools/templates/run.py`.
Substitute your new driver path. It checks transitive static Lab imports and package initializers, then prints
the module command without importing your driver. Use the command with the target name,
such as `measurement`. This check does not authorize a trial or validate outputs.

Use `from .measurement import measure` for a sibling and
`from _lib.experiments import inputs` for common code. Use explicit `CAT_CAS._lib` paths for CAT_CAS
helpers. Keep package names importable and avoid modifying `sys.path`. The
static check does not inspect dynamic imports or execute package initializers.
Use `ags-graph audit imports --against _tools/templates` to see indexed routes.
Use `ags-graph audit packages --against LANE` before adapting legacy helpers.
A candidate with a working-directory assumption still needs its launch context
checked. Dynamic edits stay unresolved. Leave frozen scripts unchanged and
route new callers through explicit package imports.

## Plan outline

- **Question and prediction** — Define the external outcome, expected direction, minimum useful effect and disconfirming observation.
- **Comparison** — Name the strongest simple baseline, matched inputs, intervention, negative control, fresh holdouts and uncertainty method.
- **Budget** — Count setup, preprocessing, inference, verification, readout and restoration. Specify the trial cap, stopping rule and invalid-run handling.
- **Evidence** — List exact inputs, versions, seeds, outputs and replay commands. For a theorem state the assumptions, counterexample search and scope of generalization.

## Report outline

- **Finding and limits** — Give the observed result with units, status and scope. Include failed controls, losses and inconclusive outcomes.
- **Evidence** — Link the frozen plan, source revision, measurements, proofs, figures and checksums. Separate historical observations from later replays.
- **Replay** — Give the working directory, exact command, dependencies, resource costs, expected output and any unavailable inputs.
- **Decision** — Record the stop or continuation decision and what would change it. Identify related work and the specific relationship.
