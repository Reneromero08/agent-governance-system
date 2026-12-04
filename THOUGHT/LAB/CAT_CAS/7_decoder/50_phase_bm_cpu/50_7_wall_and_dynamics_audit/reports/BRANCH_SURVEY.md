# Branch survey: what would move the wall

Checked all refs at `b5f4ef6da` (2026-12-01). No commit adds
`"small_wall_crossed": true` or `"distinct_phase_resource_established": true`. The
search is empty, not merely unread.

## Branches checked

```text
codex/audio-frequency-wave-substrate (catvm)
    phase VM, dihedral scalar stream, dynamic phase frame, quotient Fourier,
    small wall triad, chiral superradiant sieve.
    Every dihedral result: small_wall_crossed false, distinct_phase_resource false.
    The chiral readout reads orientation (AUC 0.609/0.507/0.582/0.508 at n=4/6/8/10)
    but no poly M*; independent B1 Theta(N); structured Kuperberg.
    CURRENT_FINDINGS.md: no distinct phase resource, no Small Wall crossing.

codex/family10h-tomography-repair
    relation orientation balance discovery: exploratory, carrier-off orientation
    0.71-0.81 of primary, net orientation small; no claim, no crossing.

codex/constraint-relational-trace-proof-campaign
    exact-product phase direction: a better SAT flow gradient
    (seed-38 separating control; 101/101 SAT near-threshold).
    Status: exact direction established as reference candidate; uniform polynomial
    trajectory bound not established; P=NP not proven. A flow mechanism, not a
    wall crossing.

codex/family10h-holonomy-integration-v1
    authority/inventory and custody work; no physical result.

codex/holo-weights-continuation
    a rank wall in MoE weights, fully mapped; a different wall from the
    orientation wall. Not relevant to the preparation hinge.

main / codex/catalytic-quantum-universal-verification
    the Wall map, the trichotomy, the horizon control, the move repair.
```

## Closest results and why they do not cross

```text
chiral readout        reads orientation, so it is a genuine readout escape.
                      The cost is the missing resonance: no poly, Kuperberg at
                      best. A readout case, not a preparation.

exact-product flow    a better gradient for the continuous SAT flow. It does not
                      create orientation and does not address the DCP hinge.
                      Useful for the dynamics line, not the Wall.

dihedral streaming    PASS_IMPLICIT_TOPOLOGY_STATE_REDUCTION_WITH_SEARCH_WORK_
                      TRADEOFF; small_wall_crossed false. A state/work tradeoff.

relation orientation  exploratory; the carrier-off control retains 0.71-0.81 of
                      the primary orientation, so the effect is not carrier-
                      specific. No claim.
```

## What would actually move the wall

```text
1  a public preparation of |g_d> for some N
2  a proof that the dihedral lower bound is polynomial
3  a physical preparation that is not a function of the public description
```

None is present on any branch. The construct side is measured-closed at the
orientation boundary; the open items are the formal lower bound and a physical
re-evaluation requiring `d` (smuggle).

## Do not repeat as new

```text
the six non-Hermitian sensors        measured, all fail chance
the chiral superradiant sieve        measured, reads but subexp/Kuperberg
the dihedral scalar stream           measured, no crossing
the quotient Fourier routes          measured, retain forbidden cost
the small wall triad                 measured, no crossing
the relation orientation balance     exploratory, carrier-off-dominated
```

The hardened gate at `02_fold_audit/stage3/hardened_gate.py` is the standard for any
future orientation claim; run it before believing a positive.
