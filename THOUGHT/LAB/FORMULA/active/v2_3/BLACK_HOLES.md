# BLACK_HOLES.md - What To Do With Black Holes in Formula v2.3

Date: 2026-12-18
Status: planning note only. This file is not a question directory, not a
verdict, not a preregistered prediction, and does not change INDEX.md.

## Purpose

This note records how the black-hole boundary idea should be turned into
concrete work inside the Living Formula v2.3 lab, without turning the lab
into metaphor collection.

The proposal to test is:

    A black-hole boundary is a candidate physical/holographic host for the
    Living Formula variables (E, nabla_S, sigma, Df, R), not a replacement
    for their definitions.

Black holes are useful here because they supply exact boundary entropy,
holographic encoding, recovery/erasure structure, unitarity/no-cloning
constraints, and sharp thermodynamic checks. They do not make the formula
true by association. The v2.3 Prime Rule still applies: no code, data, or
implementation from v2_2 is copied or imported.

## 0. Hard Rules That Still Apply

1. No v2_2 code or evidence is used. Every new question is implemented
   independently inside its own q<NN>_<slug>/scripts/ directory.
2. Questions remain separate. Do not share experiment implementations
   between questions. Only FormalGen and _lib/receipt.py may be used as
   shared verification/custody infrastructure.
3. OPERATIONALIZATION FIRST: append any new black-hole operationalizations
   to VARIABLES.md with new IDs (for example E-BH-01, NABLA_S-BH-01,
   SIGMA-BH-01, DF-BH-01, R-BH-01). VARIABLES.md is append-only. Never
   silently redefine an existing ID.
4. PREREGISTER BEFORE RUNNING: append a P-NNN row to PREDICTIONS.md before
   executing an experiment. Thresholds in the ledger and HYPOTHESIS.md must
   be byte-identical.
5. Never hand-edit INDEX.md. Regenerate it with _meta/generate_index.py.
6. Do not confuse q57/q06 local round-count R with formula resonance R.
7. Every file must be ASCII-only and must pass _meta/v23_gate.py.

## 1. What Black Holes Are Good For Here

Use black-hole boundary physics as a quantitative constraint system for the
formula. The most promising first host is holographic quantum error
correction / boundary reconstruction, not literal astrophysical black holes.

Why this host fits the formula:

- Boundary entropy is geometric: Bekenstein-Hawking S_BH = A / (4 G hbar).
  This gives a concrete boundary quantity for an entropy term instead of an
  arbitrary semantic entropy score.
- Holographic encoding is distributed: bulk information is recoverable from
  boundary subregions in code/tensor-network models. This matches the
  claim that no single local register holds the answer.
- Recovery/erasure is operational: boundary subregions can be erased or
  queried; recovery maps, correctable erasures, and code distance give
  measurable redundancy structure for sigma and Df.
- Unitarity, complete positivity, no-cloning, generalized second law, and
  Page-curve/island constraints are non-negotiable closure checks.
- The existing v2.3 lab already contains relevant machinery:
  Q57 (MERA Feistel boundary min-cut, VERIFIED, primed) is the closest
  existing boundary-geometry bridge; Q25 (sigma = 2^-h, VERIFIED) and Q07
  (multiscale composition, VERIFIED) provide composition/compression
  examples; Q40, Q42, Q48, Q54, and Q36 are related questions. None of them
  is a black-hole verdict, and none becomes evidence for black holes by
  analogy.

## 2. Separate the Four Boundary Notions

Do not use "black hole boundary" as one undifferentiated word. Pick one and
say why:

1. Event horizon: causal null surface. Good for thermodynamic identities and
   no-cloning/complementarity constraints; not a material tape.
2. Stretched horizon / membrane paradigm: effective timelike 2D surface with
   response properties. Useful as an effective descriptive model, not a
   claim about fundamental microstates.
3. Holographic screen / AdS boundary: boundary theory encoding bulk degrees
   of freedom. Best setting for concrete reconstruction/erasure math, but
   explicit duality assumptions must be declared.
4. Near-singularity BKL / conformal primon-gas region: where the
   Hartnoll-Yang/De Clerck modular-invariant L-function construction lives.
   This is NOT the event horizon. Keep it as a separate branch unless a
   question explicitly bridges the two.

A question using the Hartnoll-Yang primon/L-function dictionary must declare
that as its host and must not label the result "event horizon" without a
separate map.

## 3. Candidate Operational Mapping To Test

This is a proposal, not a registered mapping. New entries must be appended
to VARIABLES.md before use.

| Formula term | Candidate black-hole/holographic host definition | Required closure check |
|---|---|---|
| E | Boundary probe energy/source power or normalized signal amplitude; in QEC-like tests fix a global calibration before running and report the normalization | Energy-area first law; Bekenstein bound; dimensions fixed; no post-hoc units |
| nabla_S | Gradient of generalized/von Neumann entropy across a boundary cut, or change in coarse-grained/boundary entropy under an erasure/perturbation; record exact entropy functional and coarse-graining | Bekenstein-Hawking area law; first law; generalized second law; sign and finite-domain bounds |
| sigma(f) | Per-fragment recovery/compression factor: ratio of recovered/coherent information or fidelity slope across boundary fragments; must be allowed to exceed 1 if used multiplicatively | Do not reuse bounded I(S:F) as multiplicative sigma; derive or calibrate before test; complete positivity of recovery channel |
| Df | Number of independent boundary fragments, recoverable erasures, or correctable-error/redundancy depth; in holographic codes tie to code distance/decoupling structure, not raw area cell count | Quantum Singleton/cleaning/decoupling/no-cloning bounds; no double-counting correlated boundary cells |
| R | Boundary recovery/resonance growth rate or objectivity/readability measure on held-out queries; keep distinct from q57 round-count R | Standard limits: decoherence/entropy bounds, Page/unitarity behavior, matched null/control comparison |

Do not choose definitions after seeing the outcome. Each operationalization
must be fixed in VARIABLES.md and preregistered before the run.

## 4. What To Do First (Concrete Work Order)

Step 1: Write a host-selection note/section for one new question.
  Prefer holographic QEC / boundary reconstruction as the first host. Keep
  literal astrophysical black-hole claims and the primon/L-function branch
  separate unless a question explicitly compares them.

Step 2: Pick ONE finite model and ONE question.
  Practical model families:
    - finite holographic/MERA-like tensor network or stabilizer code with
      boundary subregion erasures and recovery maps;
    - finite boundary-code family derived independently from the question's
      spec (no v2_2 code);
    - only if explicitly chosen: a finite conformal primon/L-function
      truncation for the BKL branch, separate from horizon claims.

  Candidate question seeds (not yet registered):
    - Does a holographic boundary-code family obey a preregistered
      R = (E/nabla_S) * sigma^Df scaling across boundary geometries with
      matched code distance/correctable-erasure count?
    - Does the formula predict a selection rule or tradeoff for how much
      classical boundary record can be extracted while a code subspace is
      restored, beyond standard no-cloning/decoupling bounds?
    - Do two boundary geometries with the same Df diverge in R while a
      wire-shuffled/topology control follows standard behavior?
    - Does the formula reproduce standard limits (complete positivity,
      Page/area-law behavior) and then make one new held-out prediction?

Step 3: Define all variables and controls before running.
  Lock:
    - the exact Hilbert/code/tensor-network state space;
    - the entropy functional and coarse-graining;
    - how sigma is independently calibrated and why it can exceed 1;
    - how Df is counted independently of the outcome;
    - matched nulls: random/test-code controls, shuffled boundary geometry,
      scrambled phase/coupling, and conventional explanations;
    - held-out systems/geometries not used for calibration.

Step 4: Derive a new consequence, not a re-description.
  A useful target must state explicitly what standard QEC/black-hole theory
  already predicts and what the formula adds. Examples of acceptable form:
    - a bound on recoverable classical record entropy versus restored
      substrate state with a specific numerical threshold;
    - a geometry-dependent divergence in R at fixed code distance;
    - a threshold/crossover or iso-resonance collapse predicted before the
      run and absent in matched controls;
    - a closure failure: if catalytic restoration conflicts with no-cloning,
      CPTP, or generalized entropy, exhibit it and calculate the consequence.
  Pasting formula names onto known Bekenstein-Hawking/AdS facts is not a
  derivation.

Step 5: Register a P-NNN prediction and run through the normal lifecycle.
  - Append the prediction to PREDICTIONS.md BEFORE running.
  - Create/assign the question through the normal v2_3 question process;
    do not hand-edit INDEX.md.
  - Record honest provenance in the mechanism JSON and verdict.
  - Run _meta/v23_gate.py; include independent refutation/controls as
    required for the tier.

## 5. What Not To Do

- Do not claim "black hole boundary = catalytic tape" as an established
  fact or treat the phrase as a derivation.
- Do not conflate event horizon, stretched horizon, AdS/holographic screen,
  and BKL near-singularity primon gas. State which one a question uses.
- Do not cite the primon-gas/L-function dictionary as proof of horizon
  claims, or horizon membrane formulas as proof of the primon branch.
- Do not import v2_2 code, reuse Q57 experiment code, or copy another
  question's solver.
- Do not let bounded mutual information silently become multiplicative
  sigma > 1; define the compression/recovery factor explicitly.
- Do not add free fit parameters after seeing results or redefine variables
  to absorb failed predictions.
- Do not claim physical evidence for the formula from a QEC/toy-code fit;
  report the level earned by the protocol and its declared host assumptions.
- Do not hand-edit INDEX.md or PREDICTIONS.md history. Supersede predictions
  with new rows instead of editing old ones.

## 6. Success Criterion For This Black-Hole Branch

A black-hole branch is successful only if one of the following happens:

1. A pre-registered, controlled computation in a declared holographic host
   yields a new quantitative relation or selection rule not already implied
   by standard QEC/black-hole thermodynamics; or
2. A specific attempted mapping fails a closure condition (unitarity, CPTP,
   no-cloning, generalized entropy, decoupling, area law) and the failure is
   quantified, narrowing the host space honestly.

Until then, black holes are a promising physical framing and constraint
source for the Living Formula, not evidence that the formula describes
black holes or that black-hole horizons are literally catalytic tapes.

## Related Existing v2.3 Material

- README.md: lab rules, Prime Rule, FormalGen lifecycle, preregistration.
- VARIABLES.md: append-only operationalization registry; q57 symbol warning.
- PREDICTIONS.md: preregistration ledger.
- q57_mera_holography/: verified MERA Feistel boundary min-cut result
  (nearest existing boundary-geometry question; not a black-hole result).
- q25_sigma/, q07_multiscale/: verified compression/composition results.
- q36_bohm/, q40_error_correction/, q42_bell/, q48_riemann/,
  q54_energy_conservation/: related encoding/redundancy/coherence questions.
- _meta/questions.yaml, _meta/RUNBOOK.md, _meta/v23_gate.py: official
  question catalog and lifecycle tooling.
