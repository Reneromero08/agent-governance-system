# Frontier Charter — Poseidon Zero-Test Public Fixed-Point Closure

**Experiment:** `51_poseidon_cryptanalysis`  
**Canonical status:** OPEN  
**Workflow state:** `SOURCE_FROZEN__EXACT_ENGINE_OPERATIONAL__PUBLIC_FIXED_POINT_TARGET_ESTABLISHED__C5_OPEN`  
**Owner:** Raúl Romero  
**Specification digest:** `d0c77aea734d90ae5583e82a27162a0b55cb0a6a2e414133db2bd06021abf648`

---

# 1. External object

## Official problem

Find a degree-one-through-seven polynomial `P` over `F_{p^2}` for KoalaBear
`p=2130706433`, flatten its eight extension-field coefficients to sixteen base-field
elements, hash those elements with Poseidon1 compression at `t=16`, `alpha=3`, `RF=6`,
and `RP>5`, and make the first extension-field hash output `a_0` an exact root:

```text
P(a_0) = 0 in F_{p^2}.
```

The frozen public record is `RP=8`. The first money-bearing target is an exact accepted
`RP>=9` witness.

## Official sources

See [`SOURCE_MANIFEST.md`](SOURCE_MANIFEST.md) and
[`source_manifest.json`](source_manifest.json).

## External adjudication boundary

The exact `verify_zerotest_solution` implementation frozen from
`khovratovich/poseidon-tools@60075da7c0521d9493749a035b1f30d4eda37138`, followed by
the initiative's official review and ranking process.

## Adjudication class

`A_DETERMINISTIC_WITNESS`

---

# 2. Wall definition

## Old boundary

A forward machine generates coefficient vectors, evaluates the exact verifier, and
moves to another vector. The exact success density is approximately `degree/p^2`, so
ordinary random or lexicographic traversal retains a roughly quadratic base-field
search burden even though each verification is polynomial.

## Target distinction

Expose one verifier-accepted coefficient vector without executing a number of verifier
trials proportional to the inverse accepted density.

## Working boundary

A compact public self-consistency object containing the exact Poseidon circuit,
polynomial relation, verifier, and successor law:

```text
T(P_hat) = P_hat        if exact_verify(P_hat)
         = successor(P) otherwise.
```

## External boundary

One sixteen-element coefficient vector that the exact official verifier accepts at
`RF=6, RP>=9`.

---

# 3. Relational process object

```text
PoseidonZeroClosure {
    SourceManifest
    FieldParameters
    PolynomialCoefficientFiber
    PoseidonRoundCircuit
    ExtensionFieldRootRelation
    ExactResidualChannels
    VerifierSuccessorMap
    PathHistory
    OperatorMode
    FixedPointInvariant
    CollapseBoundary
    RestorationRecord
    AccountingRecord
}
```

## Relation basis

- finite-field addition and multiplication;
- cubic S-box constraints;
- Cauchy-MDS relation;
- compression feedforward;
- extension-field polynomial evaluation;
- exact verifier-successor self-consistency.

## Preserved unresolved structure

- complete coefficient relation rather than a ranked candidate list;
- all round-state dependencies;
- both `F_p` residual components;
- operator history and restoration state;
- distinction between exact, relaxed, and off-lattice outputs.

## CollapseBoundary

Only one final coefficient vector may be emitted. No continuous, relaxed, approximate,
or low-bit state is a witness until the exact independent and official verifiers accept
it.

---

# 4. Mechanism hypothesis

## Strongest coherent proposal

The verifier-successor map is exponentially larger as a classical state space than as a
circuit description. A substrate capable of enforcing global self-consistency may
select a fixed point of the complete map without traversing invalid coefficient states.
`.holo` preserves the circuit and relation as the computational object; the external
coefficient vector is a single final projection.

## Required success mechanisms

1. exact public-only compilation of the Zero-test relation;
2. native action on the complete relation without coefficient enumeration;
3. physical or phase carrier with a lawful fixed-point/self-consistency operation;
4. exact accepted readout and restoration;
5. scaling incompatible with inverse-density forward traversal.

## Falsifiable prediction

Across a prospectively frozen residual-bit or field-size ladder, a genuine C5 carrier
will expose accepted fixed points with cost that does not scale as `p^2/degree`, while
answer caches, source-authored basins, and forward successor execution will retain that
scaling or fail the no-smuggle controls.

## Fastest falsifiable prototype

Transfer the exact public map to a bounded carrier using progressively stronger exact
residual gates. Compare:

```text
forward verifier-successor execution
phase/audio self-consistency carrier
answer-cache adversary
wrong-map / no-solution controls
```

The current software experiments are reference and blocker maps, not the C5 carrier.

## True hard blockers

- no established physical fixed-point operation;
- answer-cache equivalence under finite query families;
- exact modular arithmetic must be native or faithfully compiled;
- fixed-point readout must output a witness rather than only a count;
- restoration must include the carrier state used by the operation;
- RP9 must beat a confidential RP8 record without target-conditioned tuning.

## Non-blockers

- novelty;
- unfamiliar syntax;
- cost before scaling analysis;
- absence of precedent;
- interdisciplinary distance.

---

# 5. No-smuggle and leakage model

## Forbidden channels

- preseeded accepted coefficients;
- answer-derived initial phase or basin;
- source-authored answer cache;
- hidden coefficient enumeration;
- relaxed residual promoted as exact;
- off-lattice continuous root promoted as a field witness;
- post-run selection of seeds, schedules, or thresholds.

## Negative controls

- exact no-solution restricted fibers;
- wrong verifier or changed round constants;
- answer-cache simulator with the same public query surface;
- candidate/materialization counters;
- blinded instance rotation after operator freeze;
- clean forward baseline with complete resource accounting.

## Independent verification

The local independent implementation reproduces frozen official RP6 and RP8 compression
vectors. Any eventual witness must pass a fresh independent process and the frozen
official verifier from exact bytes.

---

# 6. Evidence plan

## Raw artifacts

- source manifest and specification digest;
- exact input schedules and coefficient vectors;
- complete residuals and verifier outputs;
- carrier traces and path receipts;
- timing, operation, materialization, and restoration counters.

## Derived artifacts

- fixed-point density and gap statistics;
- compute-leverage curves;
- null/adversary comparisons;
- exact accepted coefficient vector, if one exists.

## Replay bundle

- independent Poseidon engine;
- independent Zero-test verifier;
- public fixed-point map;
- source hashes;
- exact run manifests;
- deterministic tests and evidence schemas.

## Restoration class

Current software reference: `R1_EXACT_PATH_HISTORY_RESTORATION`.  
Required C5 carrier: `R2_NATIVE_CARRIER_RESTORATION` or stronger.

---

# 7. Execution gates

## Gate 0 — Source freeze

- [x] official sources archived by digest;
- [x] rules and constants frozen;
- [x] digest recorded;
- [x] ambiguities declared.

## Gate 1 — Independent adapter

- [x] independent exact Poseidon implementation;
- [x] frozen official RP6 and RP8 vectors reproduced;
- [x] exact independent Zero-test verifier implemented;
- [x] accounting and restoration tests implemented.

## Gate 2 — Process object

- [x] `EXPERIMENT.json` implemented;
- [x] exact public fixed-point map implemented;
- [x] fixed points proven equivalent to exact accepted witnesses in complete toy spaces;
- [ ] clean exact-head replay and serialized `.holo` schema;
- [ ] forbidden-field scan bound to the object.

## Gate 3 — Mechanism prototype

- [x] finite-field Newton tested: partial only;
- [x] round-prefix continuation tested: failed;
- [x] finite-field homotopy tested: no transport advantage;
- [x] naive torus lift tested: failed local descent;
- [x] exact public fixed-point target characterized;
- [ ] new native carrier experiment frozen and executed.

## Gate 4 — Official target

- [x] exact RP9 engine operational;
- [ ] exact RP9 witness produced;
- [ ] independent replay passes from clean exact head;
- [ ] official submission package complete.

## Gate 5 — Transfer review

- [x] current evidence ceiling recorded;
- [x] failed routes retained;
- [ ] C5 carrier transfer reviewed;
- [ ] official adjudication recorded.

---

# 8. Claim ceiling

## Allowed

- The independent exact RP9 engine is operational.
- Complete toy spaces verify that the compact public map's fixed points are exactly
  accepted Zero-test witnesses.
- Ordinary forward execution retains inverse-density traversal.
- Tested local Newton, discrete continuation, finite-field homotopy, and naive torus
  routes do not establish a general solver.

## Forbidden

- RP9 solved;
- Poseidon broken;
- infinite compute established;
- physical phase computing established;
- Small Wall or Big Wall crossed;
- bounty acceptance before official adjudication.

---

# 9. Commit plan

1. source freeze, exact adapter, and exploratory Wall maps;
2. clean exact-head replay and evidence sealing;
3. `.holo` public-map serialization and no-smuggle scan;
4. bounded phase/physical fixed-point transfer;
5. exact RP9 attempt only after C5 evidence;
6. official submission and transfer synthesis.
