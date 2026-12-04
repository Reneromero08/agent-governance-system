# Exp 51 — Poseidon Cryptanalysis

**Status:** `ACTIVE__SOURCE_FROZEN__EXACT_ENGINE_OPERATIONAL__PUBLIC_FIXED_POINT_TARGET_ESTABLISHED__C5_OPEN`<br>
**Adjudication:** Class A exact witnesses; Class D for research-paper rewards<br>
**Role:** first exact prize-bearing algebraic frontier for Track 8<br>
**Active route:** Zero-test public fixed-point closure<br>
**Specification digest:** `d0c77aea734d90ae5583e82a27162a0b55cb0a6a2e414133db2bd06021abf648`<br>
**Frozen official commit:** `60075da7c0521d9493749a035b1f30d4eda37138`<br>
**Current public record:** `RF=6, RP=8`<br>
**First money-bearing target:** exact accepted `RF=6, RP>=9` witness<br>
**First ranking phase:** 2026-08-01

---

# Frontier object

Poseidon is treated as an exact algebraic dynamical system over a finite field:

```text
state
→ nonlinear S-box layer
→ linear mixing layer
→ repeated round geometry
→ constrained output boundary
```

The internal primitive is the complete algebraic constraint fiber, not a scalar input candidate.

Proposed process objects:

- `PoseidonOrbit`
- `ConstraintFiber`
- `CollisionOrbit`
- `ZeroClosureObject`
- `DensityConfinementObject`

---

# External targets

## CICO

Fixed input/output boundary with internal degrees of freedom.

Primary mechanism families:

- split-round intersection;
- resultants;
- Gröbner bases;
- Jacobian rank loss;
- MDS basis changes;
- partial-round recurrence.

## Zero-test

Polynomial coefficients generate a hash-derived field element that must be a root of the same polynomial.

Primary mechanism families:

- factor-first closure;
- root-fiber parameterization;
- fixed-point continuation;
- extension-field conjugation;
- singular-component search.

## Density

Two input defects must constrain the entire output to two multiplicative classes.

Primary mechanism families:

- output-first inversion;
- class-pattern symmetry quotient;
- defect propagation;
- split-round meet-in-the-middle;
- coset confinement invariants.

## Partial collision

Two distinct states must share an output prefix.

Primary mechanism families:

- paired orbit;
- differential/rebound structure;
- diagonal-saturated collision ideal;
- invariant subspaces;
- structural entropy reduction before distributed search.

---

# Activation gates

## Gate 0 — Source freeze

- [x] official rules archived by digest;
- [x] official implementation commit frozen;
- [x] constants and reference outputs frozen;
- [x] prize/deadline snapshot recorded;
- [x] specification digest created;
- [x] ambiguities declared in `source_manifest.json`.

## Gate 1 — Independent exact engine

- [x] base-field arithmetic implemented;
- [x] extension-field arithmetic implemented;
- [x] full and partial rounds implemented;
- [x] Grain LFSR and Cauchy-MDS layer independently implemented;
- [x] frozen KoalaBear permutation vector reproduced;
- [x] frozen official RF6/RP6 compression vector reproduced;
- [x] frozen official RF6/RP8 compression vector reproduced;
- [x] independent exact Zero-test verifier implemented;
- [x] deterministic trace and software restoration evidence implemented.

## Gate 2 — Constraint and fixed-point compiler

- [x] exact round relation represented as an executable circuit;
- [x] coefficient fiber and extension-field residual represented;
- [x] exact public verifier-successor fixed-point map implemented;
- [x] complete toy spaces prove fixed points equal exact accepted witnesses;
- [x] `EXPERIMENT.json` and frontier charter implemented;
- [ ] sparse variable graph and algebraic elimination order serialized;
- [ ] native `.holo` process object serializes and reloads;
- [ ] forbidden-field and hidden-enumeration scan bound mechanically.

## Gate 3 — CICO calibration

- [ ] reproduce relaxed sample;
- [ ] reproduce a lower-round solved structure where public;
- [ ] benchmark resultants;
- [ ] benchmark Gröbner methods;
- [ ] define RP10 mechanism and stop conditions.

## Gate 4 — Zero-test native route

- [x] direct exact verifier formulation;
- [x] factor-first/root-fiber formulation;
- [x] finite-field automatic Jacobian implemented;
- [x] reduced toy ladder executed: partial Newton basins only;
- [x] target-constant round-prefix continuation executed: not established;
- [x] finite-field homotopy executed: no transport advantage;
- [x] naive phase/torus lift executed: no exact fixed-point discovery;
- [x] compact public fixed-point target established;
- [x] production RF6/RP9 exact engine smoke executed;
- [ ] native carrier experiment exposes fixed point without inverse-density traversal;
- [ ] exact RP>=9 witness replayed independently and officially.

## Gate 5 — Density route

- [ ] inverse solver;
- [ ] class-orbit quotient;
- [ ] exact confinement verifier;
- [ ] reduced-round ladder.

## Gate 6 — Collision escalation

- [ ] enter only after named structural reduction;
- [ ] paired orbit live;
- [ ] trivial diagonal removed;
- [ ] generic-search cost separated from structural gain.

---

# No-smuggle model

Forbidden:

- known witness in prompts, fixtures, or retrieval caches;
- challenge labels controlling algebraic choices;
- relaxed verifier promoted as exact success;
- omitted state coordinates or resource costs;
- post-hoc round/metric selection;
- using production secrets or live user targets.

All work is limited to official challenge instances, test keys, and authorized research targets.

---

# First deliverable

The first deliverable is now split into an established engine layer and an open C5 layer.

Established:

1. independent exact Poseidon1 engine;
2. independent exact Zero-test verifier;
3. frozen source manifest and specification digest;
4. compact public fixed-point map whose fixed points are exactly accepted witnesses;
5. complete toy-space and production RP9 baseline evidence;
6. explicit separation between representation, compute leverage, and prize result.

Still required:

1. serialized native `.holo` relation object;
2. answer-cache and hidden-enumeration adversary;
3. carrier operation whose cost does not scale as inverse witness density;
4. clean exact-head replay package;
5. exact RP>=9 witness accepted by the official verifier.

---

# Claim ceiling

Before official acceptance:

> An independent exact Poseidon Zero-test engine and compact public fixed-point target exist; complete toy spaces verify fixed-point equivalence and ordinary forward traversal cost, while no C5 advantage or RP>=9 witness is established.

After an accepted witness:

> The specified public reduced-round challenge instance was solved and independently replayed.

Forbidden without further evidence:

- full Poseidon broken;
- production SNARK systems compromised;
- Small Wall crossed;
- Big Wall broken.
