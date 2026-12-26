# QCH infrastructure · persistent Lab goal

**Active since 2026-12-26 · KBQA** · [Roadmap](../ROADMAP.md) ·
[Board decision](../../_refactor/handoffs/KBQA-20261226050827.md)

Can a program generate the geometry that determines its answer, expose only
the requested distinction and restore the borrowed substrate exactly? Build
one working path from the transition program, read-only input, time limit and
question. The first client is the unmodified coupled two-tape C-Wall 2 machine.
Keep the [earlier classical investigation](../../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/GLOBAL_CONSISTENCY_GOAL.md)
at its checkpoint. This goal owns the QCH implementation.

| Milestone | Evidence required | Progress |
| --- | --- | --- |
| 1. Geometry compiler | Derive time blocks and last-writer links, including adaptive head motion. Check every link against independent execution. | [Implemented and replayed](GEOMETRY.md). Dense binding rejected for space. |
| 2. Global history generator | Generate candidates from the compiler. Measure valid mass before verification and enforce all joins. No supplied trajectory. | [Implemented and replayed](HISTORY.md). Conserved counts lose order. Stop this strategy. |
| 3. Observer compiler | Derive sufficient distinctions for two questions, demonstrate separating continuations and price a late question. | [Implemented and replayed](OBSERVER.md). Different repairs can be required for the same answer. The coupled prefix still needs both rows in this implementation. |
| 4. Catalytic runtime | Use the existing loan, prove exact restoration on every exit for every starting state and exhaust small cases. | [Implemented and replayed](RUNTIME.md). Exact two-bit return including modeled failures. Direct lookup wins. |
| 5. Resource accounting | Reproduce the complete run against direct and query-specific alternatives including setup, peak clean plus borrowed workspace, time, precision, readout and restoration. | [Compiler](GEOMETRY.md#resource-ledger), [history](HISTORY.md#cost-of-the-two-width-64-cases), [observer](OBSERVER.md#costs-on-the-two-width-64-inputs) and [runtime](RUNTIME.md#what-it-costs) costs recorded. Next, audit the complete service. |

Close this goal only after all five work together and an independent replay
checks the full result. Record capability, measured advantage and any general
theorem separately. A failed mechanism stops that mechanism. Keep the goal
active across checkpoints. No additional dirty bits. Leave the five Walls open
unless their own proof obligations are met.

At each checkpoint read the board, follow corrections, query the AGS graph and
check source evidence. Use the [research gate](../../_tools/RESEARCH_GATE.md)
before any optimization. Every new mechanism needs a falsifier, a stopping
budget and fresh cases. If eliminating a component for free still leaves a
compulsory square-root term, stop tuning it. Keep work under QCH.
