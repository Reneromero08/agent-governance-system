# The AGS knowledge graph

The graph covers the whole AGS repository. FormalGen is one project.
For broad questions run `ags-graph status` and `ags-graph overview`.
Pick one query below. Start with three hits and check the source before editing.

| Task | First query |
|---|---|
| Before editing shared code | `python -B -m _tools.lab seals _lib/experiments/__init__.py` checks local ledgers, drafts and Scientist records. Exit 1 means preserve the input. Resolve errors before editing. |
| Inspect an indexed input even after drift | `ags-graph audit seals --against _lib/experiments/__init__.py` |
| Locate reviewed helpers | `ags-graph audit adapters --json` matches syntax against pinned examples, with a new-caller suggestion for each match |
| Check evidence before reuse | `ags-graph audit results`, `ags-graph audit tapes` and `ags-graph audit preflight` map inputs to records. Follow [the offline replay instructions](../_tools/README.md) for the actual checks. |
| Check a legacy named input | `ags-graph audit seals --against CAT_CAS/active/birth_of_a_compass/knowability_reports/scientist_judge.py` follows [Scientist](../CAT_CAS/active/birth_of_a_compass/knowability_reports/scientist_run.py) and [Kinetic](../CAT_CAS/active/birth_of_a_compass/knowability_reports/kinetic_run.py) to their sibling files and external plans. A matching draft still needs a commit. |
| Review recent architecture changes | `ags-graph audit drift` for the last indexed commit or add `--against COMMIT_ID` for a range |
| Locate replay and capture risks | `ags-graph audit outputs` then `ags-graph audit results` |
| Inspect legacy search roots | `ags-graph audit packages --against CAT_CAS` |
| Reuse [rank, spectrum or bootstrap code](../_lib/README.md) | `ags-graph research "shared math" --kind reuse` |
| Navigate experiments and results | `ags-graph map one_digit --band 222` or `ags-graph map _research` |
| Find an investigation inside a large family | `ags-graph map self_expanding_compass --topics` |
| See which methods transferred between projects | `ags-graph research Q57 --kind transfer` |
| Find tools or check replay inputs | `ags-graph map _tools` or `ags-graph replay` |
| Trace shared implementations | `ags-graph trace EIGEN_HOLO/eigen_buddy/proofs/cybernetic_loop.py --kind reuse` |
| Find a project, question or moved file | `ags-graph find EIGEN_ALIGNMENT/lib/handshake.py` |
| Check results and limitations | `ags-graph research Q34` |
| Look for a cross-project connection | `ags-graph discover CAT_CAS/active/birth_of_a_compass --against EIGEN_HOLO` |
| Find consumers or inputs | `ags-graph trace _lib/env_paths.py`, add `--out` for inputs |
| Check callers | `ags-graph calls resolve_path` |
| Find a report or a vault note | `ags-graph docs "replay manifest"` or `ags-graph vault "phase transfer"` |

A shared name alone cannot establish a dependency. Use `--include-ambiguous`
on `trace` or `calls` to investigate uncertain matches. A missing link cannot
establish that a file is safe to remove.

## Before a refactor

From `THOUGHT/LAB` run `python3 -B _refactor/replay_audit.py impact PATH`
with a Lab-relative file. Check the [replay guide](REPLAY_GUIDE.md) for scope.
Use `audit --mode history` to verify saved hashes against Git and
`audit --mode current` to check the checkout. Neither runs an experiment.

### Checking a freeze

[Check staged records or a historical revision](REPLAY_GUIDE.md#checking-a-freeze)
before changing a file that a result depends on.

### Active question audits

[Challenge Memory and Timing Inquiry](COMPASS_REPLAYS.md#active-question-audits)
document which decisions, measurements and reports were checked.

## More detail

- [Queries, evidence and the vault](GRAPH_USAGE.md) · [Cross-project results](CONNECTIONS.md)
- [Installation and refresh](GRAPH_OPERATIONS.md) · [Manual snapshots](GRAPH_OPERATIONS.md#manual-snapshots)
- [Running heavy jobs alongside the desktop](GRAPH_OPERATIONS.md#heavy-lab-jobs)
- [Compass replay results](COMPASS_REPLAYS.md) · [Graph benchmarks and repair history](GRAPH_BENCHMARKS.md)
