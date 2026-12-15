# Vector ELO

This folder preserves the [January 2, 2026 plan](ROADMAP.md) and
[January 18 implementation record](CHANGELOG.md). The design tracked
access to files, symbols, vectors and decisions. It used ELO as search
metadata while similarity determined result order.

## What lives where

| Task | Source |
| --- | --- |
| Inspect scoring, decay and tiers | [ELO engine](../../../../../../CAPABILITY/PRIMITIVES/elo_engine.py) and [database](../../../../../../CAPABILITY/PRIMITIVES/elo_db.py) |
| Trace search logging and display | [Logger](../../../../../../CAPABILITY/PRIMITIVES/search_logger.py) and [dashboard](../../../../../../CAPABILITY/TOOLS/elo_dashboard.py) |
| Review the original geometric comparison | [Invariant search](../../../../PLATONIC_IDEALISM/experiments/invariant_search/invariant_search.py) and [saved results](../../../../PLATONIC_IDEALISM/experiments/invariant_search/invariant_search_results.json) |
| Follow related experiments | [ESAP](../ALIGNMENT_README.md) and [Phase 5 compression](../../../../FORMULA/baselines/compression_phase5/README.md) |

The engine uses update factors 16 and 8. Its decay formula uses a 30-day
time constant, retaining about 37% of the excess above 800 after 30 days.
Match losses can lower ratings below 800. Decay floors them at 800.
The historical pruning and pack proposals describe the January design.
The local experiment concerns embedding geometry and provides no ELO
convergence benchmark.
