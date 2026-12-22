# Lab tools

Use `ags-graph map _tools` for the graph, replay and maintenance guides.
Add `--json` for the full inventory, including vault tools and retired scripts.

| Task | Start here |
|---|---|
| Plan tuning or report empirical progress | [Lab research gate](RESEARCH_GATE.md) |
| Check research inputs or compatibility | [Replay checks](../_refactor/REPLAY_GUIDE.md) · `ags-graph replay` |
| Trace NEO and CatOS measurements | [Wave 56 and 57 drivers, pairs and independent audits](NEO_BRIDGE.md) |
| Triage Compass .holo files | [Artifact inventory](../_refactor/REPLAY_GUIDE.md#compass-artifact-inventory) · `ags-graph audit holo` |
| Find consumers of a file | [Graph commands](../_refactor/GRAPH_USAGE.md) · `ags-graph trace PATH` |
| Check service health | [Graph operations](../_refactor/GRAPH_OPERATIONS.md) · `ags-graph status` |
| Find an old location | [Recorded moves](../_refactor/path_aliases.json) · `ags-graph find OLD_PATH` |

Keep new maintenance tools and their checks here. Existing launchers, service
files and audit programs still use their original paths. The [HOLO source
list](holo_sources.sha256) restricts compatibility runs to reviewed scripts.
See [cross-project research](../_research/README.md) for experiments and
[shared code](../_lib/README.md) for importable implementations.
