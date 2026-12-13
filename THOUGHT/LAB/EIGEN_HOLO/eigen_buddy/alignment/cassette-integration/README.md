# Cassette Integration for ESAP

**Status:** EXPERIMENTAL - Not production ready

## Overview

This directory contains experimental code for integrating ESAP (Eigen-Spectrum Alignment Protocol) with the Cassette Network. These files were prematurely moved to production (`NAVIGATION/CORTEX/network/`) before ESAP was complete.

**Moved back to LAB on 2026-01-25** because:
1. ESAP roadmap items (ESAP.1-5) are all incomplete
2. The cassette adapter implements only part of the [alignment protocol](../../_lib/alignment/handshake.py).
3. Missing features: message types (ESAPHello/Ack/Reject), replay protection, proper tests

## Files

- [Cassette mixin](esap_cassette.py)
- [Network hub](esap_hub.py)

## Relationship to Main ESAP Implementation

Use the shared [handshake](../../_lib/alignment/handshake.py) and
[message schemas](../../_lib/alignment/protocol.py) for protocol changes.
The [handshake tests](../tests/test_handshake.py) cover that implementation.
The [held-out benchmark](../benchmarks/validation/held_out_resistance.py)
tests transfer to unseen words separately.

## When to Graduate

These files should move back to `NAVIGATION/CORTEX/network/` when:
1. [ ] ESAP.1 - Full protocol implemented per spec
2. [ ] ESAP.2 - Benchmarked with anchor sets
3. [ ] ESAP.3 - Neighborhood overlap tested
4. [ ] ESAP.4 - Compared with vec2vec approach
5. [ ] ESAP.5 - Integrated as cassette handshake artifact

See section 3.5 of the [AGS roadmap](../../../../../../AGS_ROADMAP_V4.md).

## Usage (Experimental)

```python
from esap_cassette import ESAPCassetteMixin
from esap_hub import ESAPNetworkHub

# These are NOT imported by production code
# They require the full ESAP protocol to be complete first
```
