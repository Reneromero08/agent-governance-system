# GodMode refactor mode

Adapted from Raúl's *Savant DeepSeek GodMode Refactor*. Keep this mode optional. An analysis request ends with recommendations. Preserve the reader's history, failed experiments, ideas and tests.

## Triangulate before acting

1. **Savant** uses a new named fork of the existing pack with `--mode refactor`. Ask for cross-project connections, contradictory claims, stale navigation, duplicate implementations, baselines, callers, writers, pinned contracts and an ordered blueprint. Keep the first fork's answer out of independent reviews.
2. **Lead** checks candidate paths, provenance, graph dependencies, active ownership and the exact Git state. Read tests and trace one real failure or repeated cost. Challenge Savant's strongest assumption. Preserve the original snapshot and distinguish live files from historical references.
3. **DeepSeek Flash** can independently challenge the candidate or try to disprove its assumptions using small evidence slices. Use the existing `delegate` skill with `opencode-go/deepseek-v4.1-flash` where available and authorized. One supervised lead may use direct helpers only. For a second architectural perspective, fork the same Savant base afresh. Two answers from one model share assumptions.

Before recommending consolidation, replay the proposed counterexample against both callers. Check preprocessing, thresholds, units and skip conditions. If the example fails, test the underlying claim separately and record the correction. See the [Lab verification examples](verification.md).

Return a short ranked plan. Give each candidate an exact path, evidence, counterevidence, expected benefit, blast radius, cheapest falsifier, rollback and the decision to act, investigate or leave alone. Defer a change with no demonstrated benefit. Do not promote a hypothesis to a recorded result.

## When implementation is authorized

Record the starting revision, existing dirty paths, leases and baseline test outcomes. Coordinate with active owners. Use a single Git writer. Respect local worktree, recovery, deletion and commit rules. Keep unrelated work untouched. Proceed by independently testable slices.

- **Layer 0 · Layout and compatibility.** Preview a deterministic move list. Check collisions, symlinks, case sensitivity, callers, writers and pinned paths. For approved moves use `git mv`, compare SHA-256 before and after, preserve history and emit `MOVE_LEDGER.json`, `path_aliases.json` and a tested resolver as needed. Keep archived inputs archived. Check restored locations without restoring data. Run existing tests, compilers and linters before building on the move.
- **Layer 1 · Shared behavior.** Compare semantics and failure modes as well as bytes. Preserve per-experiment outputs and historical results. Extract shared primitives into the project's common library only after characterization tests agree. Test old and new entry points, negative cases and portability. Use the project's compiler checks or strict warnings where appropriate.
- **Layer 2 · Evidence and navigation.** Index experiments, dependencies and closed dead ends. For archive triage record date, source, reason and reuse conditions in `SALVAGE.md`. Use `IDEA_GOLD_REIMPLEMENT`, `INVALID_DO_NOT_CITE` or `HISTORY_ONLY` only with sufficient evidence. List unresolved items separately. Preserve unique older versions. Verify live hashes against canonical targets and record `CANONICAL_POINTERS.json` before proposing retirement. Identical bytes do not prove a path is disposable. Review exact paths and obtain required approval before recoverable removal. Separate large datasets into indexed storage only when authorized. Prefer a deterministic map builder with `--write` and `--check` and a scoped drift check.

For large waves, give Flash disjoint slices, typically three to six where useful. Bundle just the relevant files, ownership, output schema and tests. Separate proposals from edits. Never allow overlapping writes or concurrent worker Git operations. Validate strict JSON, preserve raw failed responses in the run directory and retry only missing jobs with the same inputs. Review all diffs and tests before any authorized commit. Stop on hash drift, conflicts, unexpected outputs or regressions.

After the baseline is green, optionally build a **new** compact active-only pack with shared code, tests and ledgers. Compare its findings with the original base. Report what improved, what stayed uncertain and how to reproduce the checks.
