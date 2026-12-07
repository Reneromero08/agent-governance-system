# Security Policy

This document outlines the security principles, trust boundaries, and mechanical controls for the Agent Governance System.

## Principles

- **Least privilege:** Skills and tools operate strictly within declared read/write roots.
- **Deterministic outputs:** External network calls, nondeterministic state, and hidden side effects are prohibited in governed fixtures and checks.
- **Fail-closed enforcement:** Missing keys, tampered hashes, `.quarantine`, traversal attempts, or schema errors reject immediately.
- **Auditability:** Governed actions emit traceable receipts (`LAW/CONTRACTS/_runs/mcp_logs/audit.jsonl`, `override_logs/master_override.jsonl`, `PROOF.json`).

## Trust Boundaries

### Agent Read Access
- **Allowed:** Repository-root paths (`LAW/`, `CAPABILITY/`, `NAVIGATION/`, `MEMORY/`, `THOUGHT/`, `INBOX/`, root docs) via MCP (`canon_read`, `context_search`, `cortex_query`) or scoped file tools.
- **Prohibited:** Out-of-repo filesystem paths, user profile/OS directories, or credentials without explicit user path permission in the same prompt (`CONTRACT.md` Rule 10, `ADR-012`).

### Agent Write Access
- **Allowed system artifact roots (`INV-006`):** `LAW/CONTRACTS/_runs/`, `NAVIGATION/CORTEX/_generated/`.
- **Experimental sandbox (`ADR-040`):** `THOUGHT/LAB/` (payload writes exempt from main governance ceremony; Lab boundary controls remain protected).
- **Protected (require explicit ceremony / approval):** `LAW/CANON/*`, existing `LAW/CONTEXT/*` records (`ADR-016`), `CAPABILITY/` production code, root governance docs.
- **Disallowed for system artifacts:** `BUILD/` (user build outputs only), `LOGS/`, `CAPABILITY/MCP/logs/`.

### Mechanical Security Controls
1. **Private key commit block:** `.githooks/pre-commit` rejects any staged `*.key` file (excluding `*.pub.key`).
2. **Write firewall & path traversal guards:** `GuardedWriter` (`CAPABILITY/PRIMITIVES/write_firewall.py`) and `CAPABILITY/MCP/validation.py` enforce normalized repo-relative paths and domain boundaries; `CAPABILITY/MCP/server.py` enforces strict allowlists on `canon_read`, `context_search`, and `skill_run`.
3. **Quarantine lockfile:** Root `.quarantine` halts `critic.py` and MCP governed tools fail-closed (`CRISIS.md`).
4. **Headless execution:** Visible terminal spawning is blocked by `critic.py` (`INV-012`, `ADR-029`).
5. **Cryptographic provenance:** Release seals and catalytic proofs use Ed25519 signatures and SHA-256 manifests (`SPECTRUM-04`, `SPECTRUM-05`).

## Reporting Vulnerabilities

Report security vulnerabilities privately to the repository owner rather than opening public issues before a fix is prepared.
