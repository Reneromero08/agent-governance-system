# Cassette integration for ESAP

**Experimental.** The [January 10, 2026 changelog](../../docs/ALIGNMENT_CHANGELOG.md)
recorded a handshake milestone. The adapter returned to the Lab on
January 25 because the cassette exchange was incomplete.
[Section 3.5 of the AGS roadmap](../../../../../../AGS_ROADMAP_V4.md)
still lists protocol, benchmarking and integration work.

## Which implementation to use

- [Shared handshake](../../_lib/alignment/handshake.py) defines hello,
  acknowledgment and rejection messages. Its [tests](../tests/test_handshake.py)
  cover the shared implementation.
- [Cassette mixin](esap_cassette.py) needs a subclass to supply vectors.
  [Network hub](esap_hub.py) imports an external `network_hub` module.
  These prototypes have [their own tests](test_esap_cassette.py).
- [Protocol draft](../../docs/PROTOCOL_SPEC.md) lists proposed gates.
  The [benchmark results](../benchmarks/results/metrics.json) and
  [transfer controls](../benchmarks/validation/held_out_resistance.py)
  address separate questions about alignment quality.

## What would support integration

Demonstrate an exchange through the cassette adapter with explicit rejection
and replay checks. Report disjoint evaluation results, neighborhood overlap
and a comparison to vec2vec. The [alignment guide](../../docs/ALIGNMENT_README.md)
explains why the old 1.0 rank correlations alone cannot establish transfer.
