---
name: ags-knowledge-graph
description: Use for the AGS knowledge graph, cross-project research, refactoring and cleanup. Default to the whole AGS repo. FormalGen is one project.
---

Run `ags-graph status` and `ags-graph overview` for broad questions. Pick one follow-up with up to three hits.

- `ags-graph discover <area> --against <area>` for transfer ideas. Omit the second area to search across projects. Add `--vault` only for relevant CAT_CAS notes.
- `ags-graph trace <file>` for dependents, `--out` for inputs, or `ags-graph calls <symbol>`.
- `ags-graph find "concept"` for code or `ags-graph docs "topic"` for documentation.

Use repo or Lab relative paths. Verify leads in source. Ambiguous matches and missing edges cannot justify edits or removals. Keep results brief. Never inject the full graph.
