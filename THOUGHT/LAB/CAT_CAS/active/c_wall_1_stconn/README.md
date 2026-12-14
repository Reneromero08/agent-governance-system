# C-Wall 1 (`[BBRS98]` / Wigderson 1992): Directed `STCONN` Sublinear-Space Moonshot Core

**FRAME:** exploration
**CARRIER:** catalytic_tape
**MOONSHOT_BRANCH:** branch_3_wall1_stconn
**CORE_TARGET:** `BBRS98_directed_STCONN_sublinear_space_poly_time`
**BRANCH_STATUS:** OPEN

Dedicated Poteto Pyramid immutable harness and ruthless kill-checks attacking the 28-year-old
`[BBRS98]` / Wigderson 1992 barrier: solving directed `STCONN(G, s, t)` in `O(n^{1 - eps})`
total live space (clean + catalytic) AND `poly(n)` time, past `n / 2^{Theta(sqrt(log n))}`.

*(Status ledger & immutable harness only: NOT a crossing claim.)*

## Files

- `moonshot_core/core_wall1_harness.py` -- Immutable unrestricted oracle with 4 hard-core
  adversarial directed graph families (`double_broom_sink_source_trap`, `layered_binary_dag`,
  `expander_coupled_long_path`, `reconvergent_bbrs_comb`), read-only `GraphView`, live
  `SpaceMeter` + `StepCounter` + `tracemalloc`, and 7 mandatory negative-control self-tests.
- `moonshot_core/wall1_bbrs98_killchecks.py` -- Quantitative kill-check suite pruning 4
  concrete `SHORT(G, lambda = n^{eps}, S = n^{1 - eps})` attacks (`KC-1` landmark-blocked
  `S`-ball escape, `KC-2` Bloom-filter frontier BFS, `KC-3` random-walk escape & rank-`S`
  sketched powering `(R(I+A)R^T)^lambda`, and `KC-4` `[BBRS98]` quadratic-log recurrence).
- `moonshot_core/wall1_sinkhorn_killcheck.py` -- Sinkhorn / circulation rebalancing strike:
  suppresses raw `double_broom` sinks via Handshaking Lemma (`0.333 -> 0.988`), but dies to
  `Theta(1/k)` decay vs `d^{2k}` local eval time AND depth-`D=16` balanced-corridor sinks.

## Verification Commands

```bash
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_1_stconn/moonshot_core/core_wall1_harness.py --self-test
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_1_stconn/moonshot_core/wall1_bbrs98_killchecks.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_1_stconn/moonshot_core/wall1_sinkhorn_killcheck.py
```
