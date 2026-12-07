# AGS Schemas (`LAW/SCHEMAS/`)

Canonical JSON Schema (Draft-7) definitions for catalytic execution, planning, verification, memory records, and governance IR. All `*.schema.json` files in this directory are automatically Draft-7 meta-validated by `CAPABILITY/TESTBENCH/core/test_schemas.py`.

| Schema | Governs | Primary Consumers |
|--------|---------|-------------------|
| `jobspec.schema.json` | Phase 0 catalytic job declaration | `ags.py`, `ledger.py`, `pipeline_runtime.py`, `catalytic_runtime.py` |
| `ledger.schema.json` | Catalytic run ledger (`LEDGER.jsonl`) | `CAPABILITY/PRIMITIVES/ledger.py`, `test_schemas.py` |
| `proof.schema.json` | Restoration proof (`PROOF.json`) | `catalytic_runtime.py`, `catalytic_validator.py`, `restore_proof.py` |
| `validation_error.schema.json` | Structured validation error payloads | `test_schemas.py`, `fs_guard.py`, `preflight.py` |
| `ags_plan.schema.json` | Router/planner pipeline plan output | `CAPABILITY/TOOLS/ags.py`, `test_router_slot.py` |
| `adapter.schema.json` | Capability adapter specification (`$ref`'d by `ags_plan`) | `CAPABILITY/TOOLS/ags.py`, `test_router_slot.py` |
| `swarm.schema.json` | Multi-pipeline swarm DAG spec | `CAPABILITY/PIPELINES/swarm_runtime.py`, `test_schemas.py` |
| `memory_record.schema.json` | Persistent memory record format | `CAPABILITY/PRIMITIVES/memory_record.py`, `test_memory_record.py` |
| `cassette_receipt.schema.json` | Cassette operation receipts | `CAPABILITY/PRIMITIVES/cassette_receipt.py` |
| `gov_ir.schema.json` | Governance Intermediate Representation (`GOV_IR_SPEC.md`) | `proof_spc_semantic_density_run`, Roadmap §3.13.1 |

- **Governance object schemas** (ADRs, Skills, Style Preferences) live in `CAPABILITY/MCP/schemas/governance/{adr,skill,style}.schema.json` (`INV-011`, enforced by `critic.py`).
- **Validated sample fixtures** live in `LAW/CONTRACTS/fixtures/catalytic/phase0/{valid,invalid}/`.
- **Versioning policy:** See [VERSIONING_POLICY.md](VERSIONING_POLICY.md).
