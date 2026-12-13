# FORMALGEN - typed, certifiable mechanism algebra for THOUGHT/LAB

FormalGen turns a Lab mechanism into a **categorical string diagram** and then tries
to *break* it: fields get exact signature types, boundaries get exact rational
feasibility checks, multi-mechanism chains get assembled from reused domain proofs
with **zero new proof search**, and the whole thing is emitted as a Lean 4
certificate that a repair agent may only touch inside `-- BEGIN_PROOF` blocks.

The design is an adaptation of Marom & Buehler, `arXiv:2611.41809v1` ("FormalGen"),
applied to AGS/THOUGHT/LAB and chained to the Lab's
`thought.catalytic_receipt.v1` custody primitive.

- **Status:** frontier instrument, calibrated on a 12-mechanism Lab corpus + live `Lean 4.35.0` kernel auto-discovery.
- **Door:** `FORMALGEN/` (pillar `P2_FORMULA`, shared by CAT_CAS / EIGEN_HOLO /
  FORMULA / AGENTS).
- **Quick Frontier Recipe (How to use FormalGen correctly in any theory directory):**
  1. Check shared wire labels first so mechanisms compose into zero-search chains:
     `python3 THOUGHT/LAB/FORMALGEN/cli.py wires`
  2. Seal every `evidence_*.json` through `certify_mechanism_with_evidence(...)` (never hand-roll unchained `build_receipt()` calls):
     ```python
     from formalgen import NumericalTestSpec, certify_mechanism_with_evidence
     sealed = certify_mechanism_with_evidence(
         HERE / "my_exp.mechanism.json",
         evidence_dict,
         numerical_tests=(NumericalTestSpec("check_1", "desc", lambda: measured, predicted, rel_tol=0.05),),
         upstream_receipt_hash=prev_receipt_hash,  # optional
     )
     ```
  3. Audit your theory directory before committing (strict gate verifies chains + Lean locks + chained receipts):
     `python3 THOUGHT/LAB/FORMALGEN/cli.py audit <your_theory_dir> --strict`
- **Tests:** `PYTHONDONTWRITEBYTECODE=1 python3 -m pytest THOUGHT/LAB/FORMALGEN/tests -v`

---

### Verifying a pair of mechanisms

New experiments with two linked receipts can share the [paired driver](formalgen/paired.py).
Keep the study's Lean checks, proof IDs, replay, numerical criteria and byte
encoding in the experiment. With the usual FormalGen imports configured,
the experiment entry point can call the driver directly.

```python
from formalgen.paired import verify_pair

verify_pair(HERE, NAMES, FILES, proof=proof, bridge=bridge,
            replay=replay, seal=seal, encode=encode)
```

Pass two ordered receipt names and two local mechanism paths. The default
compares both generated receipts byte for byte. Use `create=True` for the
first issue only. A differing existing receipt stops the run. The driver
checks the upstream hash and requires two valid receipts and one certified
chain in the strict directory audit.

From `THOUGHT/LAB`, run `python3 -B _refactor/paired_replay.py` to check the
21 pinned Compass drivers and their evidence without running the experiments.
Add `--replay active_inquiry` or `--replay blind_geometry` to run one of the
two driver families with its original callbacks. Live replay needs Lean
4.35.0 and managed disk-backed Scratch. Existing verifier files remain
part of their recorded experiment hashes.

## 1. Why this exists

THOUGHT/LAB already contains mechanisms that *should* compose: a reversible XOR
tape, a `.holo` weight borrow/return session, an Ed25519 conversation bundle, a
double-centred Gram spectrum, Procrustes alignment, the Q49 `Df * alpha` negative
control, the Q55/Q56 Kuramoto threshold, the LIL_Q rescue transition, the Q32
meaning field and the market SHIFT detector. Today those bridges are argued in
prose. FormalGen makes each bridge a **checked edge**:

1. the two wires must have the **same signature** `s(x) = (N(l_x), d_x, c_x)`
   (normalised label, SI/domain dimension, mathematical type);
2. the merged domains must admit a **shared point** - bounds intersection, then a
   HiGHS LP over the joint linear constraints, then an **exact
   `fractions.Fraction`** re-verification of the returned witness;
3. only then may a chain certificate reuse the constituent
   `domain_proof_id`s without re-proving anything.

A "plausible" edge that fails either test is reported as a failure, not as a
success. That is the whole point: the screen exists to **prune false
knowledge-graph proposals**.

---

## 2. Architecture: four stages

```
FORMALGEN/
  formalgen/
    schema.py                  stage 1  objects, laws, diagrams, canonical SHA-256
    typing_and_feasibility.py   stage 2  s(x)=s(y) typing + joint rational feasibility
    composer.py                stage 3  composition, tensor, diagonal, zero-search chains
    lean_certifier.py          stage 4  Lean 4 emission, lock guard, axiom audit
  corpus/
    lab_mechanisms.py          12 Lab mechanisms + 3 negative controls
  tests/
    test_formalgen_core.py     94 deterministic tests
```

### Stage 1 - `schema.py`: typed objects and laws

- `DimensionVec` = seven SI exponents **plus** a Lab `domain_unit`
  (`prob`, `rad`, `rank`, `hash256`, `spectral_ratio`, `bits`, `s`, `GiB`, ...).
- `FieldSpec` = `name`, `label`, dimension, `math_type`, finite bounds, strictness,
  requiredness. Non-finite bounds are rejected at construction.
- `ObjectSpec` = categorical object `(X, D_X)`: fields + `LinearConstraint`s +
  explicit `NonlinearConstraint`s + a declared witness point.
- `MorphismSpec` = law `f: (X, D_X) -> (Y, D_Y)` with strict provenance
  (`source` | `derived` | `standard` | `assumed`), a `domain_proof_id`,
  assumptions, parameters and non-zero guards.
- `CommutativityClaim` = `g o f = h o k` on a shared source/target.
- `MechanismRecord` = a whole diagram, sealed with `sha256()` over canonical
  sorted-key JSON (`allow_nan=False`).

### Stage 2 - `typing_and_feasibility.py`

- `field_signature(f) -> (N(label), dim_tuple, math_type)` - aliases such as
  `df -> participation_ratio`, `c_sem -> semiotic_wave_speed`,
  `phase_error -> phase_error_rad` are applied **before** comparison, so an
  alias match succeeds while a *dimension* or *math_type* mismatch still fails.
- `match_object_interfaces(donor, recipient)` - reports typed bindings, unfilled
  required fields, and how many fields matched on label only (the false-edge
  signal).
- `check_joint_feasibility(donor, recipient, bindings)` - merges bound variables,
  rejects `missing_recorded_domain`, `individual_bound_conflict`, then solves the
  joint LP (`scipy.optimize.linprog`, HiGHS) and only accepts the result if the
  witness passes exact rational verification. Nonlinear constraints are **never
  silently dropped**: they come back in `omitted_nonlinear_constraints`.

### Stage 3 - `composer.py`

- `compose_path(path, morphisms, source)` - checks every `src == current` boundary
  and builds the nested symbolic expression `g(f(x))`.
- `identity_morphism`, `tensor_objects` (monoidal product with `L_`/`R_` disjoint
  renaming of fields, constraints and witnesses), `diagonal_morphism` (`(x, x)`).
- `validate_mechanism_diagram(mech)` - C0-C6 internal consistency checks.
- `assemble_domain_chain_proof(mechanisms)` - the proof-reuse engine: each
  mechanism contributes its internal entry->exit chain, each boundary must pass
  stage 2, and the result is a `CertifiedChainProof` with
  `zero_search_assembled=True` and a SHA-256 certificate. **No new proof search
  happens at any boundary.**

### Stage 4 - `lean_certifier.py`: the locked-statement repair contract

```lean
set_option autoImplicit false

namespace FormalGen.<mechanism>
structure Obj_<object> where ...
def Domain_<object> (s : Obj_<object>) : Prop := ...

structure Law_<morphism> where
  run : Obj_<src> -> Obj_<dst>
  domain_ok : forall x, Domain_<src> x -> Domain_<dst> (run x)

theorem <morphism>_domain_preserved ... := by
-- BEGIN_PROOF:<morphism>_domain_preserved
  exact f.domain_ok x hx
-- END_PROOF:<morphism>_domain_preserved
```

The repair contract has three independent, fail-closed checks:

| Check | Behaviour |
| :--- | :--- |
| **Lock guard** (`verify_repair_preserves_lock`) | Every proof body between `-- BEGIN_PROOF:<id>` and `-- END_PROOF:<id>` is blanked to `<PROOF_SLOT:<id>>` and the skeleton is SHA-256'd. A repair that changes **one character** of any definition, assumption or theorem statement yields `LOCK_VIOLATION`. |
| **Axiom / unfinished-work audit** (`audit_lean_certificate`) | Rejects `sorry`, `admit`, `axiom`, `opaque`, `unsafe`, `implemented_by`, and refuses a certificate missing `set_option autoImplicit false`. |
| **Kernel execution** (`certify_lean_source`) | If a `lean` binary is on `PATH`, the certificate is compiled and must exit 0 (`lean_kernel_verified`). Otherwise the status is honestly `audited_no_lean_binary` - static lock + axiom audit only, never called "verified". |

Tactic-only edits *inside* proof blocks are allowed, because the lock hash ignores
them by construction; that is the only degree of freedom a repair agent gets.

### Custody: `thought.catalytic_receipt.v1`

`CAT_CAS` tape receipts, `EIGEN_HOLO` `.holo` weight receipts, `AGENTS/cat_chat`
bundle receipts and `FORMULA` evidence receipts all share one schema
(`THOUGHT/LAB/_schemas/RECEIPT_SCHEMA.md`, `_lib/receipt.py`). In the corpus that
primitive is the wire type `catalytic_receipt_hash`; the
`cat_cas_xor_tape -> holo_borrow_return -> cat_chat_bundle_attest` chain is the
three-door custody chain, certified boundary by boundary. Hash wires are carried
as their normalised coordinate `u(h) = int(h) / 2**256 in [0, 1]` so a 256-bit
value still has a finite, checkable box.

---

## 3. The corpus (`corpus/lab_mechanisms.py`)

Twelve mechanisms, every object with a finite bounds box, meaningful linear
constraints and a witness that satisfies its own domain:

| # | Mechanism | Door | Exit wire |
| -: | :--- | :--- | :--- |
| 1 | `cat_cas_xor_tape` | CAT_CAS | `catalytic_receipt_hash`, `substrate_sha256` |
| 2 | `holo_borrow_return` | EIGEN_HOLO | `catalytic_receipt_hash`, returned-weight fidelity |
| 3 | `cat_chat_bundle_attest` | AGENTS | attested `bundle_receipt` |
| 4 | `eigen_mds_spectrum` | EIGEN_HOLO | `C(k)`, `Df`, `alpha` |
| 5 | `eigen_procrustes_align` | EIGEN_HOLO | `alignment_retrieval_accuracy` |
| 6 | `formula_df_alpha_screen` | FORMULA | `df_alpha_product` (Q49 negative control) |
| 7 | `cat_chat_phase_selector` | AGENTS | `phase_error_rad`, retained axis |
| 8 | `holo_phase_cavity` | EIGEN_HOLO | `sieved_routing_fidelity` |
| 9 | `formula_kuramoto_threshold` | FORMULA | `critical_coupling_kc`, `kuramoto_order_r` |
| 10 | `agents_lilq_context_rescue` | AGENTS | `rescue_accuracy` |
| 11 | `formula_meaning_wave_speed` | FORMULA | `semiotic_wave_speed` (`c_sem`) |
| 12 | `agents_market_shift_regime` | AGENTS | `paradigm_shift_score` |

Seven declared cross-lab bridges (all pass typing **and** exact rational joint
feasibility):

```
cat_cas_xor_tape            -> holo_borrow_return
holo_borrow_return          -> cat_chat_bundle_attest
eigen_mds_spectrum          -> eigen_procrustes_align
eigen_mds_spectrum          -> formula_df_alpha_screen
cat_chat_phase_selector     -> holo_phase_cavity
formula_kuramoto_threshold  -> agents_lilq_context_rescue
formula_meaning_wave_speed  -> agents_market_shift_regime
```

An optional 13th record, `reference_sunflower_bamboo_pair` (`door='REFERENCE'`),
preserves the paper's classical sunflower/bamboo coupling mechanics: the sunflower
stem and bamboo culm are lifted into a shared coupling state, then equilibrated
into a coupling wire with `N_m2` (flexural rigidity) and `Pa` (modulus) SI
dimensions. It is exposed by `REFERENCE_PAIR_MECHANISM`, `build_reference_pair()`
and `build_lab_mechanism_corpus_with_reference()`. The 12-mechanism Lab corpus
returned by `build_lab_mechanism_corpus()` is intentionally unchanged, so the
screen calibration count stays fixed.

### Negative controls (they must be pruned)

| Object | Trap | Caught by |
| :--- | :--- | :--- |
| `phase_error_signal_probe` | label `phase_error` but `math_type='signal_time'` in seconds, not `angle_rad` in radians | stage 2 typing (label-only match, zero typed match) |
| `wave_speed_units_trap` | label `semiotic_wave_speed` but SI dimension `m/s`, not dimensionless | stage 2 typing (dimension mismatch) |
| `df_alpha_joint_trap` | individual boxes overlap the donor spectrum, but `alpha - Df >= 7.5` is unsatisfiable inside them | stage 2 joint LP (`joint_linear_infeasible`) |

The third trap is the important one: typing alone **accepts** it (two typed
matches), so only exact joint feasibility prevents the false edge.

---

## 4. Commands

Run everything from `THOUGHT/LAB`. `FORMALGEN` is not an installed package, so the
tests bootstrap `sys.path` themselves and the one-liners set `PYTHONPATH=FORMALGEN`.

### Tests (the authoritative gate)

```bash
cd THOUGHT/LAB

# full suite, verbose
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest FORMALGEN/tests/test_formalgen_core.py -v

# quiet
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest FORMALGEN/tests/test_formalgen_core.py -q

# single concerns
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest FORMALGEN/tests/test_formalgen_core.py -k "bridge or negative_control" -v
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest FORMALGEN/tests/test_formalgen_core.py -k "lean or lock" -v
```

### One-liners (there is no installed CLI entrypoint)

```bash
# corpus summary: id, door, internal entry->exit path
PYTHONPATH=FORMALGEN PYTHONDONTWRITEBYTECODE=1 python3 -c "
from formalgen.composer import find_internal_path
from corpus.lab_mechanisms import build_lab_mechanism_corpus
for m in build_lab_mechanism_corpus():
    print(f'{m.mechanism_id:32s} {m.door:10s}', find_internal_path(m, m.entry_object, m.exit_object))
"

# certify one mechanism's Lean 4 certificate
PYTHONPATH=FORMALGEN PYTHONDONTWRITEBYTECODE=1 python3 -c "
from corpus.lab_mechanisms import get_mechanism_by_id
from formalgen.lean_certifier import certify_lean_source, generate_mechanism_lean
code, lock = generate_mechanism_lean(get_mechanism_by_id('cat_cas_xor_tape'))
r = certify_lean_source(code)
print(r.status, r.passed, lock)
"

# build a zero-search three-door custody chain
PYTHONPATH=FORMALGEN PYTHONDONTWRITEBYTECODE=1 python3 -c "
from corpus.lab_mechanisms import get_mechanism_by_id as g
from formalgen.composer import assemble_domain_chain_proof
chain = assemble_domain_chain_proof([g('cat_cas_xor_tape'), g('holo_borrow_return'), g('cat_chat_bundle_attest')])
print(chain.chain_id, chain.zero_search_assembled, len(chain.transfer_witnesses), chain.certificate_sha256[:16])
"

# check a bridge by hand: typing + joint feasibility
PYTHONPATH=FORMALGEN PYTHONDONTWRITEBYTECODE=1 python3 -c "
from corpus.lab_mechanisms import get_mechanism_by_id as g
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces
a, b = g('eigen_mds_spectrum'), g('formula_df_alpha_screen')
donor, recip = a.object_map()[a.exit_object], b.object_map()[b.entry_object]
t = match_object_interfaces(donor, recip)
f = check_joint_feasibility(donor, recip, t.matched_bindings)
print(t.all_required_filled, f.feasible, f.reason, f.exact_rational_verified)
"
```

### Lean kernel (optional)

```bash
# today: no `lean` on PATH -> status "audited_no_lean_binary" (static lock + axiom audit)
command -v lean

# with Lean 4 installed, the same certificate is kernel-checked ("lean_kernel_verified")
# pinned toolchain: leanprover/lean4:v4.35.0 (CAT_CAS/_lib/lean/lean-toolchain)
```

---

## 5. Honest limitations

- **No kernel execution without Lean.** `certify_lean_source` reports
  `audited_no_lean_binary` when no `lean` binary is on `PATH`. That is a static
  lock + axiom audit, not a kernel proof. The pinned toolchain lives at
  `CAT_CAS/_lib/lean/`, but the corpus is not compiled as part of CI.
- **12 mechanisms, not 2,225 papers.** The upstream paper calibrates on a
  materials-science corpus; this corpus is 12 hand-typed Lab mechanisms plus 3
  deliberate negative controls. Screen recall on unseen mechanisms is unknown.
- **Linear screen only.** Identities such as `Df = (sum lambda)^2 / sum lambda^2`,
  `Kc = 2 / (pi g(0))` and `c_sem^2 * sigma = nabla_S` are recorded as
  `NonlinearConstraint`s and returned in `omitted_nonlinear_constraints`. They are
  **not** verified by `check_joint_feasibility`.
- **Witnesses are declared, not searched.** Each feasible object carries a witness
  that the test suite re-checks against its own bounds and constraints; the LP
  finds *a* point, not the physically correct one.
- **The screen prunes edges; it does not discover physics.** A certified chain
  proves that the typed diagram and the rational domains are consistent. It says
  nothing about whether the law is true.
- `Df * alpha = 8e` is carried **only** as the Q49 negative control: `8e` is an
  `N = 75` artefact (`Df * alpha = 0.26 N + C`), not a conserved constant.

---

## 6. Provenance

- Method: Marom & Buehler, `arXiv:2611.41809v1` (categorical mechanism
  formalisation, signature typing, joint feasibility, proof-reuse chaining,
  locked-statement Lean repair).
- Mechanism sources are recorded per record in `source_ref`
  (`THOUGHT/LAB/CAT_CAS`, `EIGEN_HOLO/holo`, `EIGEN_HOLO/eigen_buddy`,
  `AGENTS/cat_chat`, `AGENTS/commonsense`, `AGENTS/market_bot`,
  `FORMULA/active/v2_3`, `FORMULA/FORMULA_FINAL_REPORT.md`, `ROADMAP.md` Savant
  Bridges 1/2/4/5).
- Custody: `THOUGHT/LAB/_schemas/RECEIPT_SCHEMA.md` and `_lib/receipt.py`
  (`thought.catalytic_receipt.v1`).
