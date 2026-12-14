# Cross-project studies

Use `ags-graph map _research --limit 9` to pair each study with its drivers.
Open [the results and limitations](../_refactor/CONNECTIONS.md) for the
finding you need. Use `--json` for the associated evidence and tests.

For a new study spanning projects, keep its question, comparison, control,
driver and evidence together in one folder here. Keep a single project's
experiments with that project. Put reusable functions in [shared code](../_lib/README.md)
and maintenance in [tools](../_tools/README.md).

Earlier studies remain at their recorded paths. For example, Compass checks
the exact path and SHA-256 of [the handoff driver](../_refactor/handoff_study.py).
Changing that path would break a consumer even if the bytes matched.
Use [replay checks](../_refactor/REPLAY_GUIDE.md) before changing a dependency.
