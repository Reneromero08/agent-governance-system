# Invariants

This file lists locked decisions that are invariant. Changing an invariant requires an ADR, migration plan, and major version bump because it may break compatibility.

## List of invariants

- **[INV-001] Repository structure (6-Bucket Law)** — Top-level directories (`LAW`, `CAPABILITY`, `NAVIGATION`, `MEMORY`, `THOUGHT`, `INBOX`) are stable, and every file MUST belong to exactly one bucket:
  | Bucket | Authority | Prohibitions |
  |--------|-----------|--------------|
  | `LAW/` | Supreme (Canon, Context, Contracts, Schemas) | No execution logic, no speculative research, no history distortion |
  | `CAPABILITY/` | Instrument (Tools, Skills, Primitives, MCP, Testbench) | No self-authored governance rules, no navigation planning |
  | `NAVIGATION/` | Direction (Maps, Prompts, Cortex, Proofs) | Must reflect reality, never override `LAW/` |
  | `MEMORY/` | Archive (Historical records, changelogs) | No new planning, no modified rules |
  | `THOUGHT/` | Experiment (`LAB/` sandbox, `DEPRECATED/`) | No binding force on main system, no production dependencies |
  | `INBOX/` | Gate (Human-facing review queue) | Requires canonical filename + `CONTENT_HASH` |
- **[INV-002] Token grammar** — Terms defined in `LAW/CANON/META/GLOSSARY.md` constitute a stable interface. Terms may be added but not removed or changed without deprecation.
- **[INV-003] No raw path access** — Skills must not navigate or mutate the filesystem outside declared boundaries; use `GuardedWriter` and MCP governance tools (`cortex_query`, `context_search`, `canon_read`).
- **[INV-004] Fixtures gate merges** — No code or rule change may be accepted if any fixture in `LAW/CONTRACTS/runner.py` fails.
- **[INV-005] Determinism** — Given the same inputs and canon, the system must produce identical outputs. Timestamps, random values, and external state must be injected explicitly or omitted.
- **[INV-006] Output roots** — System-generated artifacts must be written only to `LAW/CONTRACTS/_runs/` or `NAVIGATION/CORTEX/_generated/`. `BUILD/` is reserved for user outputs. (`THOUGHT/LAB/` is exempt per `CONTRACT.md` Rule 7.)
- **[INV-007] Change ceremony** — Any behavior change must add/update fixtures, update `CHANGELOG.md`, and occur in the same commit.
- **[INV-008] Cortex builder exception** — Index/cortex builders (`NAVIGATION/CORTEX/`) and `CAPABILITY/MCP/server.py` may scan the repository read-only to serve governed queries.
- **[INV-009] Canon readability** — Each active file in `LAW/CANON/` must remain readable and focused (target ≤ 300 lines excluding frozen cryptographic specs/examples; split via ADR when a normative doc becomes unwieldy).
- **[INV-010] Canon archiving** — Superseded or retired canon rules MUST be moved to `LAW/CANON/archive/` (never deleted), referenced in the superseding rule or ADR, and preserved in git history.
- **[INV-011] Schema compliance** — All Law-Like files (ADRs, Skills, Style Preferences) MUST validate against their JSON Schemas in `CAPABILITY/MCP/schemas/governance/` (`adr.schema.json`, `skill.schema.json`, `style.schema.json`).
- **[INV-012] Headless execution** — Agents and production scripts MUST NOT spawn visible external OS terminal windows (`start wt`, `cmd.exe /c start`, `xterm`, `gnome-terminal`, `CREATE_NEW_CONSOLE`); all automation runs headless (`ADR-029`, `ADR-042`).
- **[INV-013] Declared truth** — Every catalytic artifact MUST be declared in a hash manifest (`OUTPUT_HASHES.json`). If it is not hashed, it is not truth.
- **[INV-014] Disposable space** — Files under `_tmp/` directories (Catalytic domains) are strictly scratch space and must never be used as a verification source of truth.
- **[INV-015] Narrative independence** — Verification success (`STATUS: success`) is bound strictly to artifact integrity, never execution logs, reasoning traces, or chat history.
- **[INV-016] No verification without execution** — An agent may not claim a task is complete unless it executed the required verification commands (`LAW/CANON/GOVERNANCE/VERIFICATION_PROTOCOL_CANON.md`).
- **[INV-017] Proof must be recorded verbatim** — Completion claims require verbatim `git status`, test outputs, and audit outputs (inline or log path + SHA-256). Summaries are not proof.
- **[INV-018] Tests are hard gates** — A test or audit that detects violations while exiting 0 is invalid. Forbidden conditions MUST fail closed.
- **[INV-019] Deterministic stop conditions** — On verification failure: fix within scope, re-run the same commands, record new outputs, and repeat until pass or report `BLOCKED`.
- **[INV-020] Clean-state discipline** — Verification must run from a clean state for scoped paths; stop and resolve unrelated diffs before claiming completion.

## Changing invariants

1. File an ADR under `LAW/CONTEXT/decisions/` **before** modifying code or canon.
2. Include a migration and rollback plan for affected files and skills.
3. Update `LAW/CANON/GOVERNANCE/VERSIONING.md` and `LAW/CANON/canon.json` (major version bump).
4. Provide 3-way compatibility fixtures demonstrating old, new, and migration behavior.

## Verification & recovery

```bash
# Run governance critic (schemas, ADR uniqueness, canon changelog, INV-018, INV-012)
python CAPABILITY/TOOLS/governance/critic.py --verbose

# Verify all skill & contract fixtures (INV-004)
python LAW/CONTRACTS/runner.py

# Verify MCP governance parity
python CAPABILITY/MCP/verify_governance.py

# Check active canon line counts (INV-009)
python -c "from pathlib import Path; [print(f'{p.relative_to(\"LAW/CANON\")}: {len(p.read_text().splitlines())}L') for p in sorted(Path('LAW/CANON').rglob('*.md')) if 'archive' not in p.parts]"
```

**Safe to delete:** `LAW/CONTRACTS/_runs/_tmp/`, any `_tmp/` scratch dir, `BUILD/` user outputs, unrooted CAS objects via GC.
**Never delete without ceremony:** `LAW/CANON/*` (archive to `LAW/CANON/archive/` per `INV-010`), `LAW/CONTEXT/*` (append-first per `ADR-016`), rooted CAS objects, `RUN_ROOTS.json`, `GC_PINS.json`, git history.
