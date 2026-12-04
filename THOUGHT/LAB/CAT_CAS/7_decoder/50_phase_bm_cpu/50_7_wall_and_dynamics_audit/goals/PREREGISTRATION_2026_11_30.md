# Pre-registration: E1, E2, E3 (2026-11-30)

Committed **before** any cell is run. Each experiment states hypothesis, effect
size, sample size with a power figure, falsifier, and decision rule. Deviations
must be recorded in the report, not silently applied.

## Standing discipline

```text
seeds, horizon, n, L, edge count, rank, core are fixed when one parameter varies.
any parameter left free is named in the cell.
every difference gets a CI and a Fisher exact p.
a non-significant result is "undetermined", never "no effect".
claim ladder: an implementation check is L4 and is not narrated as mechanism.
scoring uses public data only.
```

## Naming

The hub axis is **`k` = number of distinct cycle nodes that receive tree edges**.
`h` is reserved for step size and is used for nothing else in this document.

## E1 -- the bare cycle, alone

**Object.** `n = 128` cycle, no tree, no hub, every node degree 2, exactly 2
solutions related by the global flip. Every other cell in this record is measured
relative to this object and it has never been studied alone.

**Free parameter:** initial voltage scale, `s` in {0.01, 0.1, 0.5}. Everything
else fixed: `h = 0.002`, clause set, instance, 128 variables, 128 edges, rank 127.

**Hypothesis.** The flow fails here because the instance is homogeneous and the
only symmetry is the global flip. Three sub-hypotheses, mutually exclusive:

```text
H1a  pinned obstruct     max-violation stays near 0.5 at every s and every
                         horizon, and voltage variance does not grow.
H1b  init-seeded         a large s breaks it: p rises with s.
H1c  slow drift          violation does not pin but also never reaches a witness
                         within T = 2000; variance grows without crossing.
```

**Sample size and power.** 20 seeds per cell at `T = 600`. Minimum detectable
difference at alpha 0.05, two-sided Fisher, is `0/20` vs `5/20` (`p = 0.047`).
Long-horizon trajectories at `T = 2000`, 5 seeds per cell, logged in full; these
are descriptive and carry no p-value.

**Deliverable.** The trajectory, not only `p`: max-violation over time, voltage
variance over time, and time-to-witness where one exists.

**Falsifier.** If any cell reaches a witness at `s = 0.01`, H1a is false.

**Decision rule.**

```text
H1a holds  -> a symmetry-breaking obstruction on homogeneous instances. This is
             the object most likely to support a proof, and the hub result is
             then a statement about how much asymmetry the flow needs.
H1b holds  -> the seed can come from the initial condition alone; the hub is only
             a stronger seed and the "coupling concentration" story is weaker.
H1c holds  -> neither pinned nor solved; the object needs a longer horizon and no
             claim is made.
```

## E2 -- stochastic versus deterministic

**Question.** Is the ODE's failure a property of local dynamics, or of
determinism?

**Same instance, same graph.** The bare cycle at `n = 128`. As an Ising model the
couplings are ferromagnetic (`J = +1` on every edge) and consistent with the XOR
charges, so the ground states are the two uniform configurations.

**Two stochastic arms, both on the identical energy landscape:**

```text
E2a  thrml 0.1.4 block Gibbs, even/odd checkerboard blocks, J=+1 ring, beta grid.
     Installed and import-checked: thrml 0.1.4, jax 0.12.1.
E2b  Langevin-ised clause flow: the SAME vector field v' = F(v) + sqrt(2*T)*xi,
     Euler-Maruyama, T grid. This arm matters more than E2a because it uses the
     actual clause energy rather than a quadratic surrogate.
```

**Pre-registered physics.** A ferromagnetic cycle with consistent charges has
domain-wall pairs costing `4J` independent of `L`. Nucleation costs
`exp(-4J/T)`; after nucleation the walls diffuse with `~L^2` steps. At fixed `T`
this is polynomial mixing, so the sampler should succeed where the ODE is `0/20`.

**Sample size.** 20 seeds per arm per temperature. For the expected contrast
`1.00` versus `0.20`, 20 per arm is far above the `0/20` vs `5/20` threshold.

**Decision rule, fixed in advance.**

```text
sampler succeeds, ODE fails   -> the wall is a DETERMINISTIC-FLOW ARTIFACT, not a
                                 property of local dynamics or of the family. The
                                 fix is noise. This closes the "remainder is
                                 dynamical" line in the record.
sampler also stalls or mixes
exponentially                 -> E3 generalises beyond the ODE; a genuine
                                 local-dynamics obstruction, and a theorem target.
```

**What this cannot show.** It changes joules per sample, not samples required.
The Gibbs circularity of section 3.2 of the session record still holds: preparing
the Gibbs state of the clause Hamiltonian at `beta = (n+2) ln 2` is the answer.
No complexity-class claim follows from either outcome.

## E3 -- replicate coupling concentration, and separate count from concentration

**Current status.** One cell: `n = 128`, `L = 80`, `k` in 1..48. It is a single
cell and must not be called structural until it replicates.

**E3a replication.** `k` as the controlled axis, extremes only, 20 seeds each:

```text
n=128  L=96   k = 1 and k = 48
n=256  L=160  k = 1 and k = 48
```

Power: a `1.00` vs `0.20` contrast at 20 per arm is well above threshold. The
falsifier is `p(k=1)` not exceeding `p(k=48)` in either new cell.

**E3b count versus concentration.** At fixed `n` and `L`, hub count and
concentration are the same axis, because `edges per hub = tree nodes / k`. Hold
`edges per hub` at 6 and vary the soft-part size:

```text
n=128  L=80   tree 48   k=8
n=256  L=160  tree 96   k=16
n=512  L=320  tree 192  k=32
```

```text
p flat across these      -> concentration is the variable
p falls with k at fixed
edges per hub            -> count matters independently
```

`n` and `L` move together in this arm by construction; that is stated, not hidden.

**E3c nucleation diagnostic.** Time-resolved voltage magnitude at hub cycle nodes
versus non-hub cycle nodes, same instance, same seeds. Each node's departure time
is the first step at which its own local violation falls below 0.45.

```text
hub departs first, then spreads   -> nucleation confirmed
all nodes move together           -> a global mode, and the mechanism story as
                                     written is wrong
```

## Out of scope

```text
Wall A, M272, phase-sensitive readout   untouched, user-authorized only
Extropic p-bits are classical           nothing here bears on the odd channel
P=NP, P=BQP                             not claimed, not approached
```

## Report

One report at the end. Claim ladder current. Every new claim either survives a
hostile pass or is withdrawn and listed. The report must state plainly which of
E1 and E2 settled the artifact-versus-obstruction question, because that is what
the programme is balanced on.
