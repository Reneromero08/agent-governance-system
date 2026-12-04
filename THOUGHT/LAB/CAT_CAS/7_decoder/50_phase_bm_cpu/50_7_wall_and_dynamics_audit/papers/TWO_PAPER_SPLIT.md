# Two-paper split: section assignments

Deliverables 1 and 2 of the goal. This document assigns every result in the record to
one paper, or to none.

## Paper 1 -- Methods: a self-administered falsification record

**Claim.** A computational research programme can be audited by its own protocol, and the
yield of that audit is a repeatable taxonomy of failure modes rather than a set of
results.

**Why it is publishable.** Self-administered reproducibility is scarce. This record has
22 withdrawn claims, each with a cause, and the harnesses are committed so a referee can
re-run and re-kill them.

**Sections.**

```text
1  Introduction: what the programme claimed, and why the claims were hard to check
2  The protocol
     pre-registration with timestamped commits
     fixed variables; any free parameter named
     Wilson and Fisher inference; "undetermined" never "no effect"
     matched nulls required
     answer-cache exclusion
     claim ladder L0-L8, implementation checks capped at L4
3  The six confound classes, with one worked example each
     inert 3-CNF padding              (192 vars were 64)
     trap basin at the initial state  (eps 1e-4 fails, 1e-3 solves)
     UNSAT counted as failure         (7/7 timeouts)
     truncation near the success horizon
     prefix-nested seeds
     unmodelled coupling parameter
4  The 22 withdrawn claims, tabulated with cause and with the test that killed them
5  Three self-caught artifacts
     Kuramoto on hardware cores: r_real = r_shuffled = 0.6806
     Kuramoto hysteresis: collapsed after sweep-initialisation fix
     coherence-as-truth: random outputs beat factual on fragment consensus
6  Cost accounting: what the protocol cost in wall time, and what it saved
7  Limitations: self-assessed levels; no external replication yet
```

**Does not require any new experiment.** Every number is already in the repository.

**Length target.** 6-8 pages.

## Paper 2 -- Negative result: an update rule, not an energy, is the obstruction

**Claim.** On a 128-variable 2-XOR instance with exactly two solutions, three plausible
design defects in a continuous relaxation are individually insufficient to explain the
failure, and the binding constraint is the update rule rather than the energy function.

**Why it is publishable.** Controlled eliminations of this shape are uncommon because they
cost as much as positive results. This one has a pre-registration, six ablation cells, an
energy ablation under a matched sampler, and a sampler ablation that isolates the effect at
`p ~ 1e-70`.

**Sections.**

```text
1  Introduction: continuous relaxations for Boolean satisfaction, and the known generic
   failure mode (spurious minima that are not witnesses)
2  Definition of the flow, the instance, and the measurement
3  The artifacts removed before any dynamics was measured (summary of Paper 1 section 3)
4  Adaptive refusal: the flow saturates its box and performs a slow boundary walk
     max|dv| never approaches 0; 84% pinned by step 20,000
     discrete assignment: 6,648 sign flips per 200,000 steps, one per coordinate per
     ~3,800 steps
5  Ablation of three design defects, pre-registered, 90/90 fail
     clamp widened to [-4,4]: pinned 0.797 -> 0.000, still 0/15
     min smoothed: violation 0.8453 -> 0.5725, still 0/15
     init scaled 10x: unchanged
6  The witness is a saddle, measured
     raw |dv| = 1.0 on all 128 coordinates at the witness
     Jacobian: 43 positive-real eigenvalues, max +1.000
     the clamp manufactures the fixed point
7  Energy ablation under a matched sampler (A and A2)
     A: both energies fail, Fisher p = 0.34/0.39/0.57
     A2: sign-flip proposals, both energies succeed 0.74-0.84
     sampler effect: p = 3.9e-71, 8.5e-58, 1.5e-70
8  Coupling-point replication (B)
     n=128 L=96: 20/20 vs 5/20, p < 1e-4
     n=256 L=160: 20/20 vs 1/20, p < 1e-4
9  Horizon and leak controls (C and D)
     C: 0/15 at T=2000, violation rises to 0.80
     D: P(correct) = 0.511 [0.439, 0.582], no leak
10  Discussion: what an update rule buys that an energy does not
11  Limitations: one instance family; 2-body XOR only; single trajectory for the
    boundary-walk characterisation
```

**Length target.** 10-12 pages.

## Paper 3 (short note, arXiv only) -- The orientation wall and its trichotomy

**Claim.** The obstruction separates into a readout statement and a preparation statement;
the readout statement is quantified by a three-case sample-complexity trichotomy.

**Why only a note.** Propositions 1 and 2 are elementary. The trichotomy is a packaging
result. Neither is a research advance, and submitting it as one would repeat the pattern
Paper 1 documents.

**Sections.**

```text
1  The two walls: readout (Proposition 1) and preparation (Proposition 2, DPI)
2  The state can carry the orientation (C2: orthogonal, antisymmetric observable)
3  The trichotomy: 1 / Theta(N/s^2) / infinity, with proof and falsifier
4  What the orientation target actually is: a preparation problem in the DCP family,
   dual to DCP (which supplies the state), and a known open problem
5  Why Shor is not a counterexample and why that is strategic
6  Selection is free, discrimination is priced (the Z_2 distinction)
```

**Length target.** 6 pages.

## Assignment table

| result | paper | reason |
|---|---|---|
| six confound classes | 1 | the protocol's yield |
| 22 withdrawn claims | 1 | the record |
| Kuramoto artifacts (2) | 1 | matched-null catches |
| coherence-as-truth | 1 | even statistic for an odd property |
| three-defect ablation | 2 | controlled elimination |
| witness-saddle Jacobian | 2 | mechanism, measured |
| energy ablation A, A2 | 2 | update rule versus energy |
| coupling replication B | 2 | the structural variable |
| horizon C, leak D | 2 | controls |
| Propositions 1 and 2 | 3 | elementary, consolidation |
| trichotomy E | 3 | the only positive result |
| QEC sweep, formula work | none | bespoke object, no external stake |
| lattice, qubit counts | 3, discussion only | resource pricing |

## What is deliberately left out

```text
the formula R = (E/grad_S) sigma^Df     bespoke; no external stake; the QEC work is
                                        a shape-without-scale result and is not
                                        submitted
the .holo architecture                  no measurement supports it; reporting it
                                        would violate the ledger
any crossing claim                      none exists
```
