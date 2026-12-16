# Cross-project studies

[**Geodesic inertia, Goodfire and the Jacobian lens**](neo_geodesics/README.md)
connects FORMULA Q38, Platonic Idealism and NEO. It includes the original
papers, Markdown reading tools, intervention results and an offline replay.

Use `ags-graph map _research --limit 9` to pair each study with its drivers.
Open [the results and limitations](../_refactor/CONNECTIONS.md) for the
finding you need. Use `--json` for the associated evidence and tests.

For a tested transfer, try `ags-graph research Q57 --kind transfer`.
[Compass on Q57](../CAT_CAS/active/birth_of_a_compass/self_expanding_compass/carrying_the_cut/REPORT.md)
matched exact flow on all 5,080 interior queries using a supplied translation
on 11 graphs. The comparison did not measure speed. See the
[inputs and limits](../_refactor/GRAPH_USAGE.md#compass-records-and-transfers).

For a new study spanning projects, keep its question, comparison, control,
driver and evidence together in one folder here. Keep a single project's
experiments with that project. Put reusable functions in [shared code](../_lib/README.md)
and maintenance in [tools](../_tools/README.md).

Earlier studies remain at their recorded paths. For example, Compass checks
the exact path and SHA-256 of [the handoff driver](../_refactor/handoff_study.py).
Changing that path would break a consumer even if the bytes matched.
Use [replay checks](../_refactor/REPLAY_GUIDE.md) before changing a dependency.
