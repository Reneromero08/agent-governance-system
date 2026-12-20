# Runs live here

This directory holds local state from running AGS. A run can be complete
and still be needed to resume a conversation or verify what happened.
Git ignores new run files. That rule grants no permission to delete them.

| What you need | Where it lives |
|---|---|
| Resume a delegate | `delegate/delegate-<receipt>.json` contains private session information. Keep the receipt handle locally. |
| Resume a partially completed batch | `delegate/result-<digest>.json` identifies the completed worker for one input. |
| Keep the final response | Use `--save-report` with the [dispatcher](../../../CAPABILITY/SKILLS/agents/delegate/SKILL.md). It prints the report path on stderr and still returns JSON on stdout. |
| Find the original Wave 36 and 37 runs | `delegate/legacy/` preserves their original folder names. [Research notes and checksums](../../../THOUGHT/LAB/CAT_CAS/experiments/agent_reviews/README.md) are versioned separately. |
| Find temporary worker files | Other coordinators default to `_tmp/delegate/`. Codex uses its managed disk Scratch payload. |

**Keep research in Git.** Put the reviewed finding, replay instructions,
inputs, results and evidence receipts in the owning study. Remove private
session metadata from public copies. A local session handle alone cannot
reproduce an experiment. Existing tracked governance receipts and fixtures
here remain versioned.
