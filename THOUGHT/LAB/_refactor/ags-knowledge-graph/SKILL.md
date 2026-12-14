---
name: ags-knowledge-graph
description: Use for the AGS knowledge graph, cross-project research, refactoring and cleanup. Default to the whole AGS repo. FormalGen is one project.
---

Run `ags-graph status` and `ags-graph overview` for broad questions. Pick one follow-up with up to three hits.

- Before experiments, use `ags-graph research Q34` or another topic. Choose `--kind transfer` for tested connections, `memory` for findings, `reuse` for code, `target` for investigations or `lead` for hypotheses. A target never changes a verdict.
- `ags-graph discover <area>` for fresh transfer ideas across projects, including one relevant CAT_CAS vault lead within the same budget. Use `--against <area>` to focus, `--no-vault` for AGS only, or `--include-reviewed` for prior work.
- `ags-graph vault "topic"` finds selected notes. Use `trace <repo-file> --vault` for backlinks.
- `ags-graph map <folder> --topics` for investigations, `map one_digit --band 222` for a run, `map _research` for studies or `map _tools` for maintenance. Map a Compass `.holo` for inputs and history. Use `ags-graph replay` for replay checks.
- `ags-graph trace <file>` for inbound links, `--out` for inputs, `--kind reuse` for matching functions, or `ags-graph calls <symbol>`. Shared code alone cannot establish a result.
- `ags-graph find "concept"` for code or `ags-graph docs "topic"` for documentation.

Use repo or Lab relative paths. Verify leads in source. Ambiguous matches and missing edges cannot justify edits or removals. Keep results brief. Never inject the full graph.
