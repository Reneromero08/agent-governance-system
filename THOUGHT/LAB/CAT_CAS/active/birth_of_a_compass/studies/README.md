# Compass studies

[Review guide](../00_Browse/README.md) · [Original observer](../ORIGINS.md) · [Experiments by number](../00_Browse/04_Gates/README.md)

| Source directories | Question | Start here |
|---|---|---|
| [Geometry](geometry/) | Which worlds can an observer distinguish? | [Geometry of knowability](geometry/geometry_of_knowability/README.md) |
| [Instruments](instruments/) | Can the observer invent a new measurement? | [Instrument invention](instruments/instrument_invention/README.md) |
| [Inquiry](inquiry/) | What should an observer pay to learn? | [Active inquiry](inquiry/active_inquiry/README.md) |
| [Phase](phase/) | Which readings need a shared clock or frame? | [Lost origin](phase/lost_origin/README.md) |
| [Memory](memory/) | What does the observer need to keep? | [Online map](memory/online_map/README.md) |
| [Cooperation](cooperation/) | When can one observer help another? | [Repair geometry](cooperation/repair_geometry/README.md) |

## Replay a frozen study

The original scripts and receipts are stored here byte for byte. Some scripts hash themselves, traverse the original flat directory, or name sibling files in committed results. Commands and relative paths inside those studies describe that original layout. To follow an old citation, open [Archived links](../COMPASS.html#references) and search by the document name or paste the relative path.

From `THOUGHT/LAB`, run the original command after the study name, omitting the Python executable.

```bash
python -B -m _tools.compass_run geometry_of_knowability run.py --check
python -B -m _tools.compass_run geometry_of_knowability -m unittest -q test_knowability
```

The [replay command](../../../../_tools/compass_run.py) uses Linux Bubblewrap to bind the real files read-only at the recorded paths for that process. It does not install links or alter the checkout. Use it for historical Python commands that expect the old layout. Scripts with external tools, persistent writes or other dependencies can require their own environment.

For scripts that import PyTorch, set `AGS_LAB_SCRATCH` to an existing disk-backed Lab scratch allocation. The process can write temporary data only in its own subdirectory there. The original reader requires its archived FormalGen auditor and Lean 4.35.0. The paired verifier separately checks current Lean and then replays the historical proof.

```bash
python -B -m _tools.compass_run --archived-formalgen self_expanding_compass -m unittest -q test_loop test_transfer
python -B -m _refactor.paired_replay --replay active_inquiry
bash _refactor/replay_compass_proofs.sh
```

## Use the current layout

Current consumers read real files directly. Use the [path resolver](../../../_lib/compass_paths.py) for historical identifiers, the [storage adapter](../../../_lib/compass_store.py) for recorded measurements, and the [Git verifier](../../../../_refactor/compass_freeze.py) for the staged tree. Keep receipt identifiers and source hashes intact. New research belongs in a subject directory and should use the physical paths.

```python
from CAT_CAS._lib.compass_paths import HOME, study
measurements = HOME / study("online_map/results.json")
```

For example, this resolves to `studies/memory/online_map/results.json`. The native independent replay is `python -B -m CAT_CAS.tools.replay_online_map`.
