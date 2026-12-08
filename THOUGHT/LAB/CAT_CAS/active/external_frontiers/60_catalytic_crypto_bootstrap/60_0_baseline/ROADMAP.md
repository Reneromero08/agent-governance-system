# Exp 60.0 — Revenue Without a Wall Break

**Status:** OPEN
**Goal:** Make the lab economically productive using current capabilities

## Actions

1. Benchmark `.holo` inference against ordinary model execution
2. Test whether available hardware can sell compute on an existing marketplace
3. Build a local ZK proving benchmark
4. Measure real electricity draw
5. Record revenue-equivalent performance, even before joining a network

## Core Metrics

### Computational
- solutions / second, proofs / second, latency, peak memory
- energy / accepted result, scaling exponent

### Economic
- gross revenue, fees, energy cost, hardware depreciation
- net revenue / hour, net revenue / joule

### Scientific Integrity
- no-smuggle pass, fresh challenge pass, external verifier pass, blind replication

## Baselines

Every experiment must compare against:
- optimized conventional implementation
- same hardware, same power measurement, same time budget
- same public inputs, same verifier

## Required Controls
- random search
- best known open-source implementation
- AI without CAT_CAS
- CAT_CAS without holographic AI
- .holo without catalytic evolution
- full stack

## Deliverable
CRYPTO_BASELINE.md
