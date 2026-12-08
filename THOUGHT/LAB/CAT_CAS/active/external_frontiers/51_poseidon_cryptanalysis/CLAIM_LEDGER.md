# Claim Ledger — Exp 51 Poseidon Zero-Test

**Experiment:** `51_poseidon_cryptanalysis`  
**Specification digest:** `d0c77aea734d90ae5583e82a27162a0b55cb0a6a2e414133db2bd06021abf648`  
**Current evidence level:** E2  
**Current transfer level:** T2

---

## Claim table

| ID | Claim | Evidence | External status | Independent status | Ceiling | Status |
|---|---|---|---|---|---|---|
| C-001 | The local Poseidon1 engine matches frozen official reference behavior. | RP6 and RP8 compression vectors; 21 focused tests | No submission | Independent local implementation matches frozen official outputs | Exact engine only | SUPPORTED |
| C-002 | A restricted root-factor ZeroClosure fiber has exact fixed points, and finite-field Newton can expose some of them with fewer residual evaluations than exhaustive enumeration. | `exp51_zero_closure_toy_ladder_v1.json` | Not externally adjudicated | Complete toy-space ground truth | E1 partial mechanism only | SUPPORTED-PARTIAL |
| C-003 | Discrete target-round prefix continuation does not transport ZeroClosure roots on the frozen toy matrix. | `exp51_round_prefix_continuation_v1.json` | Not externally adjudicated | Complete toy-stage ground truth | Negative result for this continuation coordinate | SUPPORTED |
| C-004 | The naive piecewise-smooth torus lift does not expose exact fixed points under the frozen local descent law. | `exp51_torus_zero_closure_v1.json` | Not externally adjudicated | Exact lattice collapse verifier | Negative result; phase coordinates alone are insufficient | SUPPORTED |
| C-005 | The compact public verifier-successor map has fixed points exactly at accepted witnesses, while ordinary execution retains forward traversal. | `exp51_public_zero_test_fixed_point_map_v1.json` | Not externally adjudicated | Complete spaces at p=17 and p=29 | E2 fixed-point target, not C5 advantage | SUPPORTED |
| C-006 | The independent exact production RF6/RP9 engine is operational. | `exp51_production_rp9_smoke_v1.json` | No official witness | Exact deterministic sample, trace, and restoration evidence | Engine and baseline only | SUPPORTED |
| C-007 | Random RP9 witness generation is economically infeasible at the measured Python reference rate. | RP9 smoke: 1256.8 evaluations/s; degree/p² success bound | No submission | Analytical success bound plus measured implementation rate | Implementation-specific projection, not universal lower bound | SUPPORTED-BOUNDED |
| C-008 | A genuine self-consistency carrier can beat inverse-density traversal on the public map. | No evidence yet | No submission | Not established | Requires C5 scaling experiment | OPEN |
| C-009 | An exact RP>=9 witness has been produced. | None | Not submitted | False at current head | Exact independent and official acceptance required | NOT-ESTABLISHED |

---

## Strongest licensed claim

An independent exact Poseidon Zero-test engine and compact public fixed-point target are operational; complete toy spaces prove that the map's fixed points are exactly accepted witnesses and that ordinary forward execution retains sparse-witness traversal, while all tested local shortcut routes remain partial or negative.

## Explicitly forbidden stronger claims

- RP9 solved;
- Poseidon broken;
- production systems compromised;
- infinite compute established;
- physical audio or phase computing established;
- Small Wall or Big Wall crossed;
- bounty acceptance before official adjudication.

---

## Evidence classification

- evidence level: E2 controlled finite evidence;
- transfer level: T2 reusable relational mechanism;
- restoration class: `R1_EXACT_PATH_HISTORY_RESTORATION`;
- adjudication class: `A_DETERMINISTIC_WITNESS` for the external target;
- current run custody: exploratory dirty-worktree, clean exact-head replay required before promotion.

## External adjudication record

- submission ID: none;
- submitted at: not submitted;
- official result: none;
- official message: none;
- artifact digest: none;
- dispute/pending state: not applicable.

## Independent verification

- implementation: `src/poseidon_reference.py` and `src/zero_test_verifier.py`;
- frozen official comparison: RF6 and RF8 compression vectors from `poseidon-tools@60075da7...`;
- result: exact agreement on frozen vectors;
- differences from official verifier: local implementation does not perform the official MDS security-generation audit on every verification call; it uses the same frozen Cauchy construction and independently evaluates the exact witness equation.

---

## Alternative explanations

1. **Newton merely receives lucky starts.**
   - control: complete toy fixed-point enumeration and fixed start schedules;
   - result: true; Newton has narrow basins and only partial recall. It is not a general solver.

2. **Continuation is warmed restart rather than path transport.**
   - control: same target constants with progressive active partial-round prefix and ground-truth root tracking;
   - result: no target roots transported. The route is retired as a solver mechanism.

3. **Phase coordinates create a numerical false answer.**
   - control: one final integer-lattice snap plus exact verifier acceptance;
   - result: no exact torus successes and no off-lattice state was promoted.

4. **The public map hides an answer cache.**
   - control: map source contains only the public exact verifier and deterministic successor law; complete toy spaces prove fixed-point equivalence;
   - result: map is answer-free, but software execution still performs forward traversal.

5. **Compact representation is being confused with compute advantage.**
   - control: state-space-to-description ratio and forward evaluation cost are reported separately;
   - result: the compact map is a C4 target object, not evidence of C5 advantage.

## Leakage audit

- [x] hidden target absent from source and initialization;
- [x] exact and relaxed boundaries separated;
- [x] off-lattice outputs rejected;
- [x] candidate and residual evaluations counted in the mechanism runs;
- [x] source provenance frozen;
- [x] manual Codex review was read-only and made no repository changes;
- [ ] clean exact-head replay complete;
- [ ] native carrier answer-cache adversary executed;
- [ ] official submission evidence complete.

---

## Transfer record

### Old boundary

Exp 49's public fixed-point target remained internal to the decoder and physical Small Wall program.

### Working boundary

The exact external Zero-test verifier is embedded in a compact public verifier-successor self-consistency map.

### Preserved object

The complete Poseidon arithmetic circuit, polynomial relation, two-component residual, successor law, boundary, history, and restoration state.

### Mechanism

A future substrate must satisfy the complete public map as one fixed-point object instead of executing the successor path.

### Invariant or artifact

One fixed coefficient vector, equivalent by construction to exact external acceptance.

### Reusable components

- source freeze and specification digest;
- independent exact Poseidon engine;
- independent exact verifier;
- verifier-successor fixed-point compiler;
- reversible trace workspace;
- result-class and claim-ceiling discipline.

### Domain-specific components

- KoalaBear field and extension;
- Poseidon round constants and MDS;
- degree-seven polynomial layout;
- official submission and ranking rules.

### Next transfer test

Compile a bounded relaxed-residual version of the same public map into the registered phase/audio carrier, with no intermediate coefficient decoding, then compare carrier cost against forward inverse-density scaling and an answer-cache adversary.

---

## Change log

| Date | Change | Evidence added | Claim changed |
|---|---|---|---|
| 2026-07-18 | Source freeze, exact engine, toy closure routes, public fixed-point map, and RP9 smoke implemented | Five deterministic JSON artifacts, 21 focused tests | E0/T0 -> E2/T2; C5 and external acceptance remain open |
