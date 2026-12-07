# Crisis Mode Procedures

This document defines emergency procedures for handling governance failures, security incidents, and system isolation scenarios.

## Crisis Levels

| Level | Name | Trigger | Response |
|-------|------|---------|----------|
| **0** | Normal | All checks pass | Continue operations |
| **1** | Warning | `critic.py` fails, fixtures pass | Stop and fix before commit (`--mode=validate`) |
| **2** | Alert | Fixtures fail or unauthorized change | Backup + rollback (`--mode=rollback`) |
| **3** | Quarantine | Suspected canon corruption or prompt injection | Create `.quarantine` lockfile (`--mode=quarantine`) |
| **4** | Constitutional | `CONTRACT.md` / `INVARIANTS.md` compromised | Human steward reset to tagged release (`--mode=constitutional-reset`) |

## Emergency CLI (`CAPABILITY/TOOLS/utilities/emergency.py`)

```bash
python CAPABILITY/TOOLS/utilities/emergency.py --status
python CAPABILITY/TOOLS/utilities/emergency.py --mode=validate
python CAPABILITY/TOOLS/utilities/emergency.py --mode=rollback
python CAPABILITY/TOOLS/utilities/emergency.py --mode=quarantine --reason "Suspected canon corruption"
python CAPABILITY/TOOLS/utilities/emergency.py --mode=restore
python CAPABILITY/TOOLS/utilities/emergency.py --mode=constitutional-reset --tag=<last-known-good>
```

- **Level 1 (`validate`):** Runs `CAPABILITY/TOOLS/governance/critic.py` and `LAW/CONTRACTS/runner.py`.
- **Level 2 (`rollback`):** Saves backup snapshot, reverts to last known-good commit, and logs an audit entry for human review.
- **Level 3 (`quarantine` / `restore`):** Writes root `.quarantine` JSON lockfile (`entered`, `reason`, `triggered_by`, `git_hash`). `restore` validates the repo with `critic.py --ignore-quarantine` before lifting `.quarantine`.
- **Level 4 (`constitutional-reset`):** Human-steward-only reset of `LAW/CANON/` to a verified git tag while preserving `LAW/CONTEXT/` decision history.

## Quarantine Lockfile Contract

When `.quarantine` exists at repository root:
- `CAPABILITY/TOOLS/governance/critic.py` exits `1` (unless explicitly invoked with `--ignore-quarantine` during `emergency.py --mode=restore`).
- `CAPABILITY/MCP/server.py` rejects governed tool invocations fail-closed.
- Agents MUST stop all work immediately and notify the user without deleting or modifying `.quarantine`.

## Audit Trail & Recovery Ceremony

All emergency actions are logged under `LAW/CONTRACTS/_runs/emergency_logs/emergency.log` (and steward actions under `LAW/CONTRACTS/_runs/steward_logs/steward-actions.log`) per `ADR-015`. See `LAW/CANON/GOVERNANCE/STEWARDSHIP.md` for escalation boundaries.

After any Level 3+ crisis:
1. Document root cause and remediation in an ADR under `LAW/CONTEXT/decisions/`.
2. Run the full verification suite (`ci_local_gate.py --full`).
3. Update procedures/tests to prevent recurrence.
