---
id: "ADR-028"
title: "Semiotic Compression Layer (SCL)"
status: "Accepted"
date: "2025-12-28"
confidence: "High"
impact: "High"
tags: ["compression", "semiotics", "tokens", "optimization"]
---

<!-- CONTENT_HASH: 0d2bc9bae613b5b263f1a6eb2db79d36ae8f5442c9951d41e3a66ad53eeacbcc -->

# ADR-028: Semiotic Compression Layer (SCL)

## Context
Standard RAG and context-stuffing methods are token-inefficient. "The Living Formula" suggests maximizing minimal information ($f$) raised to the power of fractal depth ($D_f$). We observe that 90% of token usage in agentic systems is repetitive boilerplate (structure, headers, known context).

## Decision
We establish the **Semiotic Compression Layer (SCL)** as the primary method for agent-to-agent and system-to-agent communication.

### Core Mechanism: The Symbol (`@ID`)
Instead of transmitting full text, we transmit **Symbols**.
- **@C3**: "Canon > User" (implies full text of Contract Rule 3).
- **@T:critic**: "The Critic Tool" (implies path, usage, arguments).
- **@F0**: "The Living Formula" (implies the entire driver philosophy).

### The Symbolic IR (Intermediate Representation)
Agents operating in "Autonomous Mode" (Ants) shall prefer a **Symbolic IR** over natural language.
- **Input**: `{"task": "@S12", "target": "@T:api/v1"}`
- **Output**: `{"status": "success", "ref": "hash:a8f9..."}`

### Requirements
1. **Codebook (@B0)**: The Rosetta Stone. Must be auto-generated and strictly versioned.
2. **Expansion Tooling**: Agents must have a tool (`codebook_lookup`) to "explode" a symbol into full text if they lack semantic understanding.
3. **Canonical Prefix**: All SCL symbols use the `@` prefix for easy regex detection.

## Consequences
1. **Token Reduction**: Symbolic references compress repeated governance pointers in prompts and IR.
2. **Precision**: Ambiguity is removed. `@I5` / `I5` maps deterministically to Invariant 5.
3. **Drift Resistance**: Changing prose text preserves the symbol identifier until a major version bump.
4. **Current Home (ADR-046)**: Protocol specifications (`SPC_SPEC.md`, `GOV_IR_SPEC.md`, `CODEBOOK_SYNC_PROTOCOL_COMPLETE.md`) live in `NAVIGATION/CORTEX/docs/`, and the SCL/SPC reference tooling (`codebook_lookup.py`, `scl_validator.py`, `scl_cli.py`, `generate_tokenizer_atlas.py`) lives under `CAPABILITY/TOOLS/spc/` alongside `THOUGHT/LAB/COMMONSENSE/CODEBOOK.json` (feeding `AGS_ROADMAP_V4.md` §3.13.1).
