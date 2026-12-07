# System Map (6-Bucket Architecture)

Top-level layout of the Agent Governance System (`INV-001`, updated per `ADR-046`):

```text
agent-governance-system/
├── AGENTS.md                   # Active agent operating contract
├── AGS_ROADMAP_V4.md           # Active master roadmap (unfinished phases)
├── CHANGELOG.md                # Release & governance changelog
│
├── 1. LAW/                     # Supreme Authority (Rules, Decisions, Contracts, Schemas)
│   ├── CANON/                  # Active Canon (18 files registered in canon.json) + archive/ (INV-010)
│   ├── CONTEXT/                # decisions/ (ADRs), preferences/ (STYLE), archive/
│   ├── CONTRACTS/              # runner.py, ags_mcp_entrypoint.py, fixtures/, _keys/, _runs/ (incl. _tmp/, _cache/)
│   └── SCHEMAS/                # Canonical JSON Schemas (jobspec, ledger, proof, ags_plan, adapter, swarm, gov_ir, ...)
│
├── 2. CAPABILITY/              # Instruments (Code, Skills, Primitives, MCP, Tests)
│   ├── MCP/                    # Pure-stdlib stdio MCP server (server.py, 8 tools, governance schemas)
│   ├── TOOLS/                  # governance/ (critic.py, admission.py, schema_validator.py), catalytic/, utilities/, ags.py, cleanup.py, elo_dashboard.py
│   ├── PRIMITIVES/             # GuardedWriter/write_firewall, preflight, verify_bundle, restore_runner, signature, elo_*, token_receipt
│   ├── PIPELINES/              # pipeline_runtime, pipeline_verify, swarm_runtime
│   ├── SKILLS/                 # ADR-017 governed skills (governance/, agents/, utilities/, inbox/, commit-manager/, mcp-toolkit/, ...)
│   ├── CONFIG/                 # CAPABILITIES.json, CAPABILITY_PINS.json, CAPABILITY_REVOKES.json
│   └── TESTBENCH/              # Active pytest suites (01_core/, core/, catalytic/, integration/, adversarial/, mcp-capability-tests/)
│
├── 3. NAVIGATION/              # Direction (Maps, Prompts, Cortex, Proofs)
│   ├── maps/                   # SYSTEM_MAP.md (this file), ENTRYPOINTS.md
│   ├── PROMPTS/                # Prompt policy & handoff canon (hashed via PROMPTS_CANON_SHA256SUMS.json)
│   ├── CORTEX/                 # cassettes/resident.db, docs/ (living protocol specs), network/, semantic/, _generated/
│   └── PROOFS/                 # Release seals (RELEASES/v3.9.0), catalytic & compression proof harnesses
│
├── 4. MEMORY/                  # Historical Archives
│   └── ARCHIVE/                # Historical changelogs, planning archives, and preserved records
│
├── 5. THOUGHT/                 # Experimental Sandbox (Exempt from Main Ceremony per ADR-040)
│   ├── LAB/                    # Active research sandboxes (.agent-root isolated: CAT_CAS, FORMULA, TURBO_SWARM, SPC, COMMONSENSE)
│   └── DEPRECATED/             # Retired research prototypes awaiting review
│
└── 6. INBOX/                   # Human-Facing Review Gate
    ├── INBOX.md                # Triage index
    └── MM-DD-YYYY-HH-MM_*.md   # Canonical signed reports (DOCUMENT_POLICY.md)
```

## Runtime & MCP Flow

- **MCP Integration (`ADR-004`, `ADR-021`):** Clients invoke `LAW/CONTRACTS/ags_mcp_entrypoint.py` → pure-stdlib `CAPABILITY/MCP/server.py` (stdio JSON-RPC 2.0) → 8 tools (`canon_read`, `context_search`, `context_review`, `cortex_query`, `governance_check`, `skill_discovery`, `skill_run`, `session_info`) → rotating audit log at `LAW/CONTRACTS/_runs/mcp_logs/audit.jsonl`.
- **Catalytic Pipeline Flow (`CMP-01`, `SPECTRUM-02..06`):** `CAPABILITY/TOOLS/ags.py` (`plan`/`route`/`run`/`admit`/`preflight`) → `LAW/SCHEMAS/` validation → `CAPABILITY/PIPELINES/` & `CAPABILITY/TOOLS/catalytic/` → `GuardedWriter` / `CAPABILITY/PRIMITIVES/` → `LAW/CONTRACTS/_runs/` receipts, immutable `_cache/`, and `PROOF.json` → `restore_runner.py`.

See [ENTRYPOINTS.md](ENTRYPOINTS.md) for where to make changes by task type.
