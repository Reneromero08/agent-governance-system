# AGS & THOUGHT/LAB Feature Map

Shared surface vocabulary for humans and agents (Lauren Tan Phase-2 Feature Map).
Update this file whenever adding or changing a live CLI surface, MCP tool, governance gate, or Lab door.

---

## 1. Core Governance & Deterministic Guardrails (`MAIN`)

| Surface | Entrypoint / Location | Exact Verification Command |
| :--- | :--- | :--- |
| **MCP stdio server (12 tools, including four board tools)** | `LAW/CONTRACTS/ags_mcp_entrypoint.py` (`CAPABILITY/MCP/server.py`) | `python3 LAW/CONTRACTS/ags_mcp_entrypoint.py --test` |
| **Governance Critic** | `CAPABILITY/TOOLS/governance/critic.py` | `python3 CAPABILITY/TOOLS/governance/critic.py` |
| **Deterministic Architecture & Diagnostic Guardrails** | `CAPABILITY/TOOLS/governance/deterministic_guardrails.py` | `python3 CAPABILITY/TOOLS/governance/deterministic_guardrails.py --self-test` |
| **Skill Contract Fixture Runner** | `LAW/CONTRACTS/runner.py` | `python3 LAW/CONTRACTS/runner.py` |
| **Risk-Complete Local CI / Push Gate** | `CAPABILITY/TOOLS/utilities/ci_local_gate.py` | `python3 CAPABILITY/TOOLS/utilities/ci_local_gate.py --full` |
| **Pre-Commit Boundary Router** | `.githooks/pre-commit` (`MAIN`, `LAB_PAYLOAD` and Lab boundary controls) | Automatic on `git commit` (never mix `MAIN` & `THOUGHT/LAB/`) |
| **Pre-push** | `.githooks/pre-push` | Main and boundary changes need a fresh receipt for the candidate and remote base. Pure Lab payload follows the Lab route. |
| **Release verification** | [Release guide](../PROOFS/CRYPTO_SAFE/VERIFICATION_GUIDE.md) | `python -m CAPABILITY.TOOLS.catalytic.verify_release --repo-dir . --version "$VERSION" --require-complete` |

## 2. Opt-In Engineering & Hardening Skills (`CAPABILITY/SKILLS/governance/`)

All three Tan-pattern skills declare `disable-model-invocation: true` so ambient context stays lean.

| Skill | Purpose | Contract Runner Invocation |
| :--- | :--- | :--- |
| **`correct-escalate`** | 5-rung Mistake Escalation Ladder (`Architecture -> Types -> Lint -> Test -> Prose`) with historical-bug proof check | `python3 CAPABILITY/SKILLS/governance/correct-escalate/run.py <in.json> <out.json>` |
| **`interrogate-diff`** | Proof-only adversarial review: drops speculative critiques; only bugs proven by a failing command survive | `python3 CAPABILITY/SKILLS/governance/interrogate-diff/run.py <in.json> <out.json>` |
| **`prose-ablation`** | Blinded 3-arm prose ablation planner & cross-family judge scorer (`full` vs `domain_only` vs `minimal_root`) | `python3 CAPABILITY/SKILLS/governance/prose-ablation/run.py <in.json> <out.json>` |
| **`agents/formalgen-verify`** | Opt-in subprocess wrapper over `THOUGHT/LAB/FORMALGEN/cli.py` (`check` / `graph` / `certify` with Lean 4.35.0 kernel) | `python3 CAPABILITY/SKILLS/agents/formalgen-verify/run.py <in.json> <out.json>` |

[Birdseye](../../CAPABILITY/SKILLS/agents/birdseye/SKILL.md) reuses a reviewed snapshot. [Delegate](../../CAPABILITY/SKILLS/agents/delegate/SKILL.md) coordinates scoped tasks. Both are shared across main and the Lab.

## 3. `THOUGHT/LAB/` Doors (Exempt Research Sandbox — `LAB_CONTRACT.md`)

| Lab Door | Core Role | Primary Verification Command |
| :--- | :--- | :--- |
| **`CAT_CAS/`** | Catalytic tape, holonomy proofs, Lean 4.35 library, Lab gates | `python3 THOUGHT/LAB/CAT_CAS/tools/lab_gate.py` |
| **`FORMALGEN/`** | Compositional category-theoretic formalization, `*.mechanism.json` CLI, genetic mutators, Lean 4.35.0 locked-statement certifier, & `formula_evidence` receipts | `python3 THOUGHT/LAB/FORMALGEN/cli.py check` (auto-runs in `lab_gate` & `ci_local_gate --full` on science changes) |
| **`FORMULA/`** | Formula & physics discovery (`active/v2_3` strict verdict schema + fixtures) | `python3 THOUGHT/LAB/FORMULA/active/v2_3/_meta/test_generator.py` |
| **`EIGEN_HOLO/`** | Spectral alignment (`eigen_buddy`) + `.holo` borrow/return weights & `holo_weights` receipts | `env -u PYTHONPATH python3 -m pytest THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/alignment/tests THOUGHT/LAB/EIGEN_HOLO/holo/tests -q` |
| **`AGENTS/`** | `cat_chat` (Ed25519 via `cryptography`), `feral_resident` (unit-sphere memory), `turbo_swarm` (provenance ledger), `commonsense`, `market_bot`, `model_tests` | `python3 -m pytest THOUGHT/LAB/AGENTS/feral_resident/tests THOUGHT/LAB/AGENTS/turbo_swarm/tests -q` |
| **[Platonic Idealism](../../THOUGHT/LAB/PLATONIC_IDEALISM/README.md)** | Alignment research and links to related projects | `python3 -m pytest THOUGHT/LAB/PLATONIC_IDEALISM/test_inventory.py -q` |
| **[Swarm](../../THOUGHT/LAB/AGENTS/turbo_swarm/README.md)** | Delegation history, inventory and ownership | `python3 -m pytest THOUGHT/LAB/AGENTS/turbo_swarm/test_swarm_inventory.py -q` |
| **`ORACLE/`** | Cross-platform FastAPI + ES6 visualizer over `CAT_CAS` topological oracles | `python3 THOUGHT/LAB/_refactor/check_pinned_contracts.py` |
| **`_lib/`** | Shared Lab primitives: `receipt.py` (`thought.catalytic_receipt.v1`), `spectral.py`, `stats.py`, `formula.py`, `env_paths.py`, `bridges/` | `python3 THOUGHT/LAB/_lib/receipt.py --self-test && python3 THOUGHT/LAB/_lib/bridges/bridge1_spectrum_vs_8e.py --self-test` |
