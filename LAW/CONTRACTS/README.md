# Contracts

The `LAW/CONTRACTS/` directory contains the execution and fixture machinery that enforces rules within the Agent Governance System:

- **Fixtures** (`LAW/CONTRACTS/fixtures/`, `CAPABILITY/SKILLS/*/fixtures/`): Concrete deterministic test cases (`input.json` + `expected.json`) capturing invariants and skill contracts.
- **Runner** (`runner.py`): Discovers and executes all skill fixtures in parallel and fails closed on any mismatch or missing `expected.json` (`INV-004`, `INV-018`).
- **MCP Entrypoint** (`ags_mcp_entrypoint.py`): Canonical ADR-021 stdio launcher for `CAPABILITY/MCP/server.py`.
- **Artifact Root** (`_runs/`): Primary system-generated output root (`INV-006`, `ADR-015`, `ADR-045`).

Artifact JSON Schemas live in `LAW/SCHEMAS/`; governance object schemas (ADRs, Skills, Style Preferences) live in `CAPABILITY/MCP/schemas/governance/` (`INV-011`).
