# Start a Lab experiment

Preview four synthetic examples from the Lab root with `python -B -m _tools.lab run templates`.
The preview compiles one Lean identity and prints output hashes without creating files.
These examples test the wiring. They carry no research claim.

| Starting point | Replace for your lane | Verification |
|---|---|---|
| [Measurement](measurement.py) | Ordered [readings](readings.json), pinned input bytes, parameters and metric | Compare all JSON fields, types and order within arrays |
| [Proof](proof.py) | [Lean source](Identity.lean), SHA-256 and declaration count | Compile pinned bytes and compare full ordered names and axiom lists |
| [Figure](figure.py) | Drawing, scale and labels | Match the complete PNG, including encoder output |
| [HOLO](cartridge.py) | Operator, carrier, coordinates and named source pins | Validate the canonical JSON seal and compare all fields. Binary cartridges need their native audit. |

## Use one template

1. Create a new module inside the assigned experiment directory. Adapt [run.py](run.py) and the chosen example there. Keep only the targets you support. The figure and cartridge examples reuse the measurement reader. Run from the Lab root with the Lab interpreter.
2. Pin reviewed inputs with `sha256sum`. Replace the synthetic data, parameters and claims. Store model revisions, ordered inputs, seeds and versions when relevant. Keep timing and machine metadata separate from deterministic output. Record the exact source revision and any working edits in the report.
3. For tuning follow the [research gate](../RESEARCH_GATE.md), including the frozen plan and `--before` check. For CAT_CAS use the [mission templates](../../CAT_CAS/templates/EXPERIMENT.json) where required. These examples do not authorize a trial.
4. For a module named `lane.study`, first run `python -B -m lane.study.run measurement --capture` to create one new file. Repeat with `python -B -m lane.study.run measurement` to verify it. Substitute `proof`, `figure` or `cartridge` as needed. The shared examples refuse command-line capture. Missing, changed or redirected evidence must fail.
5. Commit the reviewed inputs, driver, results, report and receipt together within the lane. Keep the originals when adding a later interpretation. For a broadly reusable check, register a fixed target in [the launcher](../lab.py).

## Check imports before a first run

From the Lab root, try `python -E -s -B -m _tools.lab imports _tools/templates/run.py`.
Substitute your new driver path. It prints direct local imports and the module
command without importing your driver. Use the command with the target name,
such as `measurement`. This check does not authorize a trial or validate outputs.

Use `from .measurement import measure` for a sibling and
`from _lib.experiments import inputs` for common code. Use explicit `CAT_CAS._lib` paths for CAT_CAS
helpers. Keep package names importable and avoid modifying `sys.path`. The
static check does not inspect dynamic imports or execute package initializers.
Use `ags-graph audit imports --against _tools/templates` to see indexed routes.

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
