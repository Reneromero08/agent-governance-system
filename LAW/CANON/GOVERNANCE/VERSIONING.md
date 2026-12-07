# Versioning, Deprecation & Migration Policy

This document defines the canon version, compatibility contracts, deprecation lifecycle, and atomic migration rules for the Agent Governance System. *(Consolidates archived `DEPRECATION.md` and `MIGRATION.md` per `ADR-046`.)*

## Canon version

```
canon_version: 3.1.0
```

- **Major (`X.0.0`)** — Breaking changes (removing/renaming tokens, changing invariants, incompatible schema changes).
- **Minor (`3.X.0`)** — Backward-compatible governance/rule additions, consolidations, or non-breaking refinements.
- **Patch (`3.1.X`)** — Clarifications or typographical fixes with no behavioral impact.

`LAW/CANON/canon.json` (`"version"`) MUST stay synchronized with `canon_version` above.

## Compatibility contracts

- **Tokens:** Within a minor version series, existing glossary tokens remain valid. Breaking changes require a major bump and migration path.
- **Skills:** Each skill declares `required_canon_version` in `SKILL.md` and verifies compatibility before execution.

## Deprecation policy & windows

| Item Type | Standard Deprecation Window | Notes |
|-----------|-----------------------------|-------|
| Canon rules | 2 major versions or 90 days | Dual-path compatibility during window unless retired via explicit Sovereign ADR |
| Token grammar | 1 major version or 30 days | Update `LAW/CANON/META/GLOSSARY.md` |
| Skills | 1 minor version or 14 days | Update `SKILL.md` status to `Deprecated` |
| Cortex / Artifact schemas | 1 major version or 30 days | Preserve historical proof verification (`LAW/SCHEMAS/VERSIONING_POLICY.md`) |

### Deprecation ceremony
1. File `ADR-NNN-deprecate-*.md` (or subsystem retirement ADR) documenting replacement and rationale.
2. Add a `[!WARNING]` deprecation notice in the affected Canon/Glossary/Skill file.
3. Maintain compatibility fixtures covering old and new paths during the window (where applicable).
4. Record under `### Deprecated` in `CHANGELOG.md`.

### Removal / archiving ceremony
1. Confirm deprecation window elapsed or explicit user-approved retirement ADR is accepted.
2. Move superseded Canon rules to `LAW/CANON/archive/` (`INV-010`, never delete); remove retired non-canon code/skills per `ADR-010`.
3. Update all references, record under `### Removed` in `CHANGELOG.md`, and bump version (`major` for breaking removals).

### Early / emergency removal
Security vulnerabilities or critical defects may bypass standard deprecation windows, provided an emergency ADR documents the risk, a migration path is stated, and the version is bumped appropriately.

## Breaking migration protocol

1. **Migration ADR with rollback plan:** Every breaking migration MUST include an explicit rollback plan in its ADR before implementation begins.
2. **3-way compatibility fixtures:** Provide fixtures verifying (a) old baseline, (b) new target, and (c) migration conversion old → new.
3. **Changelog notice:** Document breaking changes under `### ⚠️ BREAKING CHANGES` in `CHANGELOG.md`.
4. **Atomic rollback invariant:** *Migrations must be atomic. Partial migrations are not acceptable.* If any verification step fails mid-migration, stop immediately, restore via git, record the failure in the migration ADR, and fix before retrying.
5. **Post-migration record:** Update the migration ADR with completion date and verification results, and confirm `critic.py`, `runner.py`, and `verify_governance.py` all pass.
