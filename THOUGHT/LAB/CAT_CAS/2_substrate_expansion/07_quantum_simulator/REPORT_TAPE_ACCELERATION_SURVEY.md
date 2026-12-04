# The Tape Is a Cache, Not an Entropy Engine

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** nineteenth pass; survey of the catalytic tape-acceleration
  reports
- **Claim ceiling:** source audit of existing reports. No new experiment; no
  claim that CPU saturation accelerates computation.

## 0. What the repo actually contains

The 42 report is one of many. The relevant catalytic acceleration reports are:

```text
2_substrate_expansion/12_structured_tape_acceleration/REPORT.md
3_physics_complexity/17_temporal_bootstrap/REPORT.md
3_physics_complexity/19_catalytic_computronium/REPORT.md
6_frontier_phases/42_computational_event_horizon/.../28_holographic_entropy_screen/
7_decoder/50_phase_bm_cpu/50_5_7_entropic_boundary/
7_decoder/50_phase_bm_cpu/50_2_phase_locked_network/
7_decoder/50_phase_bm_cpu/50_4_holo_eigenbasis/
```

They do not say "higher entropy makes compute faster." They say something
more specific and more useful.

## 1. Structured tape acceleration (Experiment 12)

The passive tape test:

```text
3 tape types: random, structured pre-seeded, antistructured
4 depths: 4, 6, 8, 10
15 iterations each, 180 solves
```

Result:

```text
entropy injection is invariant across all tape types at all depths (std=0.0)
XOR operands are determined by tree topology and leaf values, not tape content
bits erased: 0
tape restorations: 100%
```

The passive tape cannot accelerate the classic solver. The tape content does
not change the work.

The active cache exploits are different:

```text
Root Cache: depth 10, 349,525 XOR -> 1 XOR (349,525x reduction, O(1) solve)
Cache Efficiency: 1 entry = 100% speedup; diminishing returns beyond root
Multi-Tree: tree fingerprint, 0 false hits, graceful fallback
Warm-Tape Replay: 21,845x speedup
Cross-Depth Transfer: depth-6 cache -> depth-8 tree, 49.7% XOR reduction
bits erased: 0
tape restorations: 100%
```

The acceleration comes from a **pre-seeded cache entry** and a tape-aware
algorithm reading it. It is not entropy. The tape is an active cache.

## 2. Temporal bootstrap (Experiment 17)

The mechanism:

```text
pre-seed phase: a valid SAT solution is written to the tape
solve phase: read the pre-seeded assignment, validate the checksum,
             verify each clause in O(M)
restoration phase: XOR-reverse the scratch and the pre-seed
```

Results:

```text
12 vars, 40 clauses: 4,096 search -> ~92 ops, 44.5x
16 vars, 50 clauses: 65,536 -> ~116 ops, 565x
20 vars, 70 clauses: 1,048,576 -> ~160 ops, 6,550x
24 vars, 90 clauses: 16,777,216 -> ~204 ops, 82,200x
28 vars, 110 clauses: 268,435,456 -> ~248 ops, 1.08e6x
32 vars, 130 clauses: 4,294,967,296 -> ~292 ops, 1.47e7x
aggregate: 3,940 catalytic ops vs 4.58e9 search, 1.16e6x
bits erased: 0
tape integrity: 100% (26/26 SHA-256)
```

This is a cache of the answer, not a solver. The report itself says the
pre-seed phase writes a valid SAT solution to the tape. The O(M) verify is
real; the search is not performed.

This is the same object as the `20_10.8`/`49_8` answer-cache boundary: it
accelerates when the answer is already on the tape.

## 3. Catalytic computronium (Experiment 19)

The setup:

```text
8 KB event-horizon sector, 65,536 microstates
12-round SPN scrambler
Hawking decompressor
full catalytic restoration: 0 bits erased, 0.0 J
partial restoration: 16,384/32,768/49,152/65,536 bits erased
```

The reversible tape round-trip is real. The black-hole thermodynamics is a
metaphor; the 42 audit standard would classify the physical framing as
over-claimed. The reusable part is the reversible tape, not the event horizon.

## 4. Entropic boundary and cacheline coupling

`50_5_7_ENTROPIC_BOUNDARY_GEOMETRY.md`:

```text
432 rows
holdout accuracy 1.000000
measured contention delta 16.429834
within-load carrier/boundary correlation 0.996774
within-load jitter/boundary correlation 0.000000
verdict PHASE5_7_ENTROPIC_BOUNDARY_CONFIRMED
```

But the same file states:

```text
It does not claim physical holography, AdS/CFT, quantum coherence,
physical Kuramoto, Landauer violation, zero heat, or thermodynamic
entropy reduction.
```

The later Phase 6 bridge:

```text
PHASE5_7_PHASE6_PUBLIC_INVARIANT_REJECTED_BY_5_9V_CONTROLS
RESIDUAL_ARTIFACT_ONLY
```

`50_2_PHASE2_CACHELINE_PHASE_COUPLING.md`:

```text
CACHELINE_PHASE_COUPLING_REJECTED
real_r 0.004660-0.043476, same scale as cyclic-shift nulls
```

Cache contention did not produce phase lock.

## 5. Cache hologram afterimage

`50_4_PHASE4B_CACHE_HOLOGRAM_AFTERIMAGE.md`:

```text
2560/2560 hash restored
real .holo mean contrast 190.743 cycles
random reversible contrast 183.938 cycles
verdict PHASE4B_CACHE_AFTERIMAGE_PRESENT_GENERIC
```

The report says the random reversible schedule also creates a strong generic
cache afterimage. It explicitly does not prove physical holography, physical
entropy reduction, or a Phase 6 crossing. The meaningful object is a cache
residency afterimage, not an entropy engine.

## 6. The 42 entropy screen

`42.28-intrinsic`:

```text
80 trials, 8 load levels, 4M events, 256-byte XOR braid
80/80 SHA-256 restores
D_eff 1.01 -> 1.05
```

`42.27`:

```text
forward 30,840,160 ns
backward 34,728,710 ns
ratio 1.1261
```

The load effect is a tiny timing-feature dimensionality shift, not a speedup.
The backward pass was 12.6% slower.

## 7. The verdict

The "massive catalytic acceleration" in the repo is **structured tape/cache
acceleration**, not CPU saturation.

- Passive tape: no acceleration; entropy injection is invariant.
- Active tape: acceleration from pre-seeded cache entries; up to 349,525x.
- Temporal bootstrap: acceleration from a pre-seeded SAT solution; O(M) verify.
- CPU saturation: tiny timing-feature deformation (`D_eff 1.01 -> 1.05`);
  no work reduction; backward pass slower.

The tape is memory. The entropy of the tape is not a fuel. The acceleration
requires useful structure already on the tape, and a tape-aware algorithm
that reads it. If the structure is the answer, the speedup is a cache hit, not
a computation.

## 8. The correct next test

If the goal is to test the catalytic tape on the phase selector, the test is:

```text
random tape vs pre-seeded partial assignment vs pre-seeded full witness
measure steps to witness, wall time, tape bytes, restoration error
```

The prediction from Experiment 12:

```text
random tape: no acceleration
partial pre-seed: acceleration proportional to the cached structure
full witness pre-seed: O(1) verify, but that is an answer cache
```

CPU saturation is a separate variable. The V20 load test is ready; it will show
whether saturation changes steps or only wall time.

The tape is a cache. The cache is the resource. The entropy is a label.

## 9. Sources

```text
2_substrate_expansion/12_structured_tape_acceleration/REPORT.md
3_physics_complexity/17_temporal_bootstrap/REPORT.md
3_physics_complexity/19_catalytic_computronium/REPORT.md
6_frontier_phases/42_computational_event_horizon/04_cosmos/28_holographic_entropy_screen/REPORT_EXP_42_28_INTRINSIC.md
6_frontier_phases/42_computational_event_horizon/04_cosmos/27_arrow_of_time/REPORT_ARROW_OF_TIME.md
7_decoder/50_phase_bm_cpu/50_5_7_entropic_boundary/PHASE5_7_ENTROPIC_BOUNDARY_GEOMETRY.md
7_decoder/50_phase_bm_cpu/50_2_phase_locked_network/PHASE2_CACHELINE_PHASE_COUPLING.md
7_decoder/50_phase_bm_cpu/50_4_holo_eigenbasis/PHASE4B_CACHE_HOLOGRAM_AFTERIMAGE.md
```
