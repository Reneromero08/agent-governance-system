"""Four-stage FormalGen pipeline: Corpus -> Compose -> Discover -> Test & Verify.

Wires the categorical core (``schema``/``composer``/``lean_certifier``), the
compositional graph, and the genetic mutators into one custody-bearing flow.
Every accepted mechanism and every certified chain emits a canonical
``thought.catalytic_receipt.v1`` receipt on the ``formula_evidence`` layer,
loaded from ``THOUGHT/LAB/_lib/receipt.py`` under a private module name so it
can never collide with another lab's ``_lib`` package.

Run the miniature end-to-end check with:

    PYTHONDONTWRITEBYTECODE=1 python3 FORMALGEN/formalgen/pipeline.py --self-test
"""
from __future__ import annotations

import copy
import importlib.util
import math
import re
import sys
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

if __package__:
    from .equations import record_obligations
    from .mutators import fault_check_mutation
    from .composer import CertifiedChainProof, assemble_domain_chain_proof, validate_mechanism_diagram
    from .lean_certifier import (
        LeanCertificationResult,
        certify_lean_source,
        certify_point,
        equation_lock_sha256,
        generate_chain_reuse_lean,
        generate_mechanism_lean,
        map_parallel,
    )
    from .schema import (
        DIM_DIMENSIONLESS,
        DIM_SPECTRAL,
        PROVENANCE_TAGS,
        FieldSpec,
        MechanismRecord,
        MorphismSpec,
        ObjectSpec,
        effective_verification_tier,
        sha256_record,
    )
else:  # executed directly as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from formalgen.equations import record_obligations
    from formalgen.mutators import fault_check_mutation
    from formalgen.composer import (  # type: ignore[no-redef]
        CertifiedChainProof,
        assemble_domain_chain_proof,
        validate_mechanism_diagram,
    )
    from formalgen.lean_certifier import (  # type: ignore[no-redef]
        LeanCertificationResult,
        certify_lean_source,
        certify_point,
        equation_lock_sha256,
        generate_chain_reuse_lean,
        generate_mechanism_lean,
        map_parallel,
    )
    from formalgen.schema import (  # type: ignore[no-redef]
        DIM_DIMENSIONLESS,
        DIM_SPECTRAL,
        PROVENANCE_TAGS,
        FieldSpec,
        MechanismRecord,
        MorphismSpec,
        ObjectSpec,
        effective_verification_tier,
        sha256_record,
    )

RECEIPT_LAYER = "formula_evidence"
RECEIPT_SCHEMA = "thought.catalytic_receipt.v1"
_RECEIPT_MODULE_NAME = "formalgen_lab_receipt_v1"
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_EMPTY_CORPUS_SHA = sha256_record({"formalgen": "corpus", "state": "empty"})
_COMPILER_OUTPUT_LIMIT = 2000


# --------------------------------------------------------------------- receipt
def _find_receipt_path() -> Path:
    direct = Path(__file__).resolve().parents[2] / "_lib" / "receipt.py"
    if direct.is_file():
        return direct
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "_lib" / "receipt.py"
        if candidate.is_file():
            return candidate
    raise ImportError("Cannot locate THOUGHT/LAB/_lib/receipt.py for the FORMALGEN pipeline")


def _load_receipt_module() -> Any:
    """Load the Lab receipt shim under a private name (no ``_lib`` collisions)."""
    loaded = sys.modules.get(_RECEIPT_MODULE_NAME)
    if loaded is not None:
        return loaded
    path = _find_receipt_path()
    spec = importlib.util.spec_from_file_location(_RECEIPT_MODULE_NAME, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for receipt shim at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_RECEIPT_MODULE_NAME] = module
    spec.loader.exec_module(module)
    if getattr(module, "SCHEMA_ID", None) != RECEIPT_SCHEMA:
        raise ImportError(
            f"Unexpected receipt schema {getattr(module, 'SCHEMA_ID', None)!r}; expected {RECEIPT_SCHEMA!r}"
        )
    return module


def _checked_parent_hash(parent_receipt_hash: Optional[str]) -> Optional[str]:
    if parent_receipt_hash is None:
        return None
    if not _SHA256_RE.match(parent_receipt_hash):
        raise ValueError(f"parent_receipt_hash {parent_receipt_hash!r} is not a 64-hex SHA-256 digest")
    return parent_receipt_hash


# --------------------------------------------------------------- source review
@dataclass(frozen=True)
class SourceReviewVerdict:
    passed: bool
    issues: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {"passed": self.passed, "issues": list(self.issues)}


def source_review(mech: MechanismRecord) -> SourceReviewVerdict:
    """Corpus-stage fail-closed review of a candidate mechanism record."""
    issues: List[str] = []

    if not mech.source_ref or not mech.source_ref.strip():
        issues.append("S0: source_ref is empty")

    object_map = mech.object_map()
    for role, object_id in (("entry", mech.entry_object), ("exit", mech.exit_object)):
        obj = object_map.get(object_id)
        if obj is None:
            continue  # C0/C1 diagram errors report the missing object
        if not obj.has_recorded_domain():
            issues.append(f"S1: {role} object {object_id!r} has no recorded domain condition")

    for morphism in mech.morphisms:
        if morphism.provenance not in PROVENANCE_TAGS:
            issues.append(
                f"S2: morphism {morphism.morphism_id!r} has invalid provenance {morphism.provenance!r}"
            )

    issues.extend(validate_mechanism_diagram(mech))

    if not issues:
        try:
            record_obligations(mech)
        except (KeyError, ValueError, ArithmeticError) as exc:
            issues.append(f"S4: invalid recorded witness or law: {exc}")

    has_witness = any(obj.witness is not None for obj in mech.objects)
    if not mech.predeclared_test_criteria and not has_witness:
        issues.append("S3: no predeclared test criterion and no recorded witness state")

    return SourceReviewVerdict(passed=not issues, issues=tuple(issues))


# ------------------------------------------------------------ numerical testing
@dataclass(frozen=True)
class NumericalTestSpec:
    test_id: str
    description: str
    evaluator: Callable[[], int | float]
    predicted: int | float
    rel_tol: float = 0.05


def _receipt_number(value: object) -> int | float:
    """Keep the v1 float encoding for small counts, preserving larger integers exactly."""
    if not isinstance(value, (Real, Decimal)):
        raise ValueError("expected a real number")
    if isinstance(value, Integral) and abs(int(value)) >= 2**53:
        count = int(value)
        str(count)  # Check Python's decimal digit limit before adding it to the JSON result.
        return count
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite number")
    # For example, 1e23 round-trips as text but the float is 8,388,608 short.
    if isinstance(value, (Decimal, Fraction)) and abs(number) >= 2**53 and value == int(value):
        return int(value)
    # Decimal and rational inputs must survive the JSON spelling. Wider
    # floating-point types must survive conversion to a Python float.
    replayed = Fraction(str(number)) if isinstance(value, (Decimal, Fraction)) else number
    if replayed != value:
        raise ValueError("measurement loses precision in the receipt")
    return number


def run_numerical_test(spec: NumericalTestSpec) -> Dict[str, Any]:
    """Evaluate a predeclared numerical prediction against its measured value."""
    result: Dict[str, Any] = {
        "test_id": spec.test_id,
        "description": spec.description,
        "predicted": None,
        "rel_tol": None,
        "actual": None,
        "relative_error": None,
        "passed": False,
        "error": None,
    }
    try:
        predicted = result["predicted"] = _receipt_number(spec.predicted)
        tolerance = result["rel_tol"] = _receipt_number(spec.rel_tol)
        if tolerance < 0:
            raise ValueError("rel_tol must be non-negative")
        actual = result["actual"] = _receipt_number(spec.evaluator())

        if isinstance(actual, int) or isinstance(predicted, int):
            # Mixed float/int subtraction otherwise rounds the integer before
            # taking the difference. Compare before rounding the displayed error.
            error = abs(Fraction(actual) - Fraction(predicted)) / (abs(Fraction(predicted)) or 1)
        else:
            # Preserve the exact stored error for historical v1 receipts.
            error = abs(actual - predicted) / (abs(predicted) or 1.0)
        reported = float(error)
        if not math.isfinite(reported):
            raise ValueError("relative error is not finite")
        result["relative_error"] = reported
        result["passed"] = actual == predicted if tolerance == 0 else error <= tolerance
    except Exception as exc:  # noqa: BLE001 - rejected measurements still need a serializable result
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


# --------------------------------------------------------------- acceptance
@dataclass(frozen=True)
class PipelineAcceptanceRecord:
    mechanism_id: str
    record_sha256: str
    source_review: SourceReviewVerdict
    lean_certification: Dict[str, Any]
    numerical_results: Tuple[Dict[str, Any], ...]
    canonical_receipt: Dict[str, Any]
    accepted: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mechanism_id": self.mechanism_id,
            "record_sha256": self.record_sha256,
            "source_review": self.source_review.to_dict(),
            "lean_certification": dict(self.lean_certification),
            "numerical_results": [dict(r) for r in self.numerical_results],
            "canonical_receipt": dict(self.canonical_receipt),
            "accepted": self.accepted,
        }


def _lean_result_dict(result: LeanCertificationResult) -> Dict[str, Any]:
    output = result.compiler_output or ""
    if len(output) > _COMPILER_OUTPUT_LIMIT:
        output = output[:_COMPILER_OUTPUT_LIMIT] + "...[truncated]"
    return {
        "passed": result.passed,
        "status": result.status,
        "lean_binary_available": result.lean_binary_available,
        "lock_sha256": result.lock_sha256,
        "certificate_sha256": result.certificate_sha256,
        "audit_errors": list(result.audit_errors),
        "compiler_output": output,
    }


def registration_receipt(mech, review, lean_info, numerical_results, parent_hash):
    """Rebuild the v1 registration commitment from its recorded inputs."""
    record_sha256 = mech.sha256()
    acceptance_payload = {
        "mechanism_id": mech.mechanism_id,
        "record_sha256": record_sha256,
        "source_review": review.to_dict(),
        "lean_status": lean_info["status"],
        "lean_lock_sha256": lean_info["lock_sha256"],
        "numerical_results": [dict(r) for r in numerical_results],
    }
    pre_sha256 = parent_hash or _EMPTY_CORPUS_SHA
    post_sha256 = sha256_record(acceptance_payload)

    return _load_receipt_module().build_receipt(
        layer=RECEIPT_LAYER,
        operation="formalgen_register_mechanism",
        pre_sha256=pre_sha256,
        post_sha256=post_sha256,
        parent_receipt_hash=parent_hash,
        pure_catalytic=(pre_sha256 == post_sha256),
        metadata={
            "pipeline": "formalgen",
            "stage": "test_and_verify",
            "mechanism_id": mech.mechanism_id,
            "door": mech.door,
            "source_ref": mech.source_ref,
            "record_sha256": record_sha256,
            "mutation_operator": mech.mutation_operator,
            "parent_mechanisms": list(mech.parent_mechanisms),
            "source_review_passed": review.passed,
            "source_review_issues": list(review.issues),
            "lean_status": lean_info["status"],
            "lean_lock_sha256": lean_info["lock_sha256"],
            "numerical_tests_run": len(numerical_results),
            "numerical_tests_passed": sum(1 for r in numerical_results if r["passed"]),
        },
    )


# ------------------------------------------------------------------- pipeline
def _is_mutated_mechanism(mech: MechanismRecord) -> bool:
    return bool(mech.mutation_operator or any(m.retained_from for m in mech.morphisms))


def _certify_mechanism_lean(
    mech: MechanismRecord,
    review: SourceReviewVerdict,
    record_sha256: str,
) -> Dict[str, Any]:
    """Run skeleton and equation-witness Lean checks for one mechanism."""
    lean_code, _lock_sha = generate_mechanism_lean(mech)
    lean_result = certify_lean_source(lean_code)
    lean_info = _lean_result_dict(lean_result)
    lean_info.update(
        scope="structural",
        skeleton_status=lean_result.status,
        skeleton_lock_sha256=lean_result.lock_sha256,
        evaluated_laws=[],
        point_status="not_run",
        equation_witness_verified=False,
        combined_assumptions=[],
        opaque_laws=[],
        unresolved_conditions=[],
        observations=[],
    )
    if not review.passed:
        lean_info.update(passed=False, status="failed", audit_errors=list(review.issues))
    else:
        proof = record_obligations(mech)
        assumptions = [a for law in mech.morphisms for a in law.assumptions]
        lean_info["combined_assumptions"] = list(dict.fromkeys(assumptions + proof.model_assumptions))
        lean_info.update(evaluated_laws=proof.evaluated_laws, opaque_laws=proof.opaque_laws,
                         unresolved_conditions=proof.unresolved, observations=proof.observations)
        if proof.evaluated_laws:
            # Embedded experiment proofs use the original verifier's limit.
            point_source = proof.lean(record_sha256)
            point = certify_point(point_source, timeout_seconds=180 if proof.observations else 30)
            lean_info.update(
                point_status=point.status,
                point_sha256=point.certificate_sha256,
                lock_sha256=equation_lock_sha256(point_source),
            )
            if point.status == "lean_kernel_verified":
                lean_info["scope"] = ("partial_equation_witness" if proof.opaque_laws or proof.unresolved
                                      else "equation_witness")
                lean_info["equation_witness_verified"] = lean_info["scope"] == "equation_witness"
            if not point.passed:
                lean_info.update(
                    passed=False,
                    status="audited_no_lean_binary" if point.status == "audited_no_lean_binary" else "failed",
                    audit_errors=list(point.audit_errors),
                    compiler_output=point.compiler_output,
                )
    return lean_info


def precertify_mechanisms(
    mechanisms: Sequence[MechanismRecord],
    *,
    workers: Optional[int] = None,
) -> Dict[str, Tuple[SourceReviewVerdict, Dict[str, Any]]]:
    """Run independent Lean certifications in parallel keyed by canonical record_sha256.

    Mutated mechanisms (which depend on previously registered parent records) are skipped
    so register_mechanism evaluates them sequentially against live registry state.
    """
    unique: Dict[str, MechanismRecord] = {}
    for mech in mechanisms:
        if _is_mutated_mechanism(mech):
            continue
        digest = mech.sha256()
        if digest not in unique:
            unique[digest] = mech
    if not unique:
        return {}

    def _certify_one(item: Tuple[str, MechanismRecord]) -> Tuple[str, Optional[Tuple[SourceReviewVerdict, Dict[str, Any]]]]:
        digest, mech = item
        try:
            review = source_review(mech)
            lean_info = _certify_mechanism_lean(mech, review, digest)
        except (KeyError, ValueError):
            # Defer validation errors to sequential register_mechanism so error
            # handling and reporting remain identical to serial execution.
            return digest, None
        return digest, (review, lean_info)

    results = map_parallel(_certify_one, list(unique.items()), workers=workers)
    return {digest: payload for digest, payload in results if payload is not None}


class FormalGenPipeline:
    """Corpus -> Compose -> Discover -> Test & Verify, with custody at each step."""

    def __init__(self) -> None:
        self._receipt = _load_receipt_module()
        self._mechanisms: Dict[str, MechanismRecord] = {}
        self._records: Dict[str, PipelineAcceptanceRecord] = {}
        self._registration_order: List[str] = []
        self._chain_results: List[Dict[str, Any]] = []
        self._last_receipt_hash: Optional[str] = None

    # ------------------------------------------------------------- accessors
    @property
    def receipt_module(self) -> Any:
        return self._receipt

    @property
    def last_receipt_hash(self) -> Optional[str]:
        return self._last_receipt_hash

    def registered_mechanisms(self) -> Tuple[MechanismRecord, ...]:
        return tuple(self._mechanisms[mid] for mid in self._registration_order)

    def acceptance_record(self, mechanism_id: str) -> PipelineAcceptanceRecord:
        try:
            return self._records[mechanism_id]
        except KeyError:
            raise KeyError(f"Mechanism {mechanism_id!r} is not registered in this pipeline") from None

    # ------------------------------------------------------- stage 1+4: corpus
    def register_mechanism(
        self,
        mech: MechanismRecord,
        numerical_tests: Sequence[NumericalTestSpec] = (),
        parent_receipt_hash: Optional[str] = None,
        *,
        require_equations: bool = True,
        _precertified: Optional[Mapping[str, Tuple[SourceReviewVerdict, Dict[str, Any]]]] = None,
    ) -> PipelineAcceptanceRecord:
        """Run source review, Lean certification, and numerical tests; emit a receipt."""
        if mech.mechanism_id in self._records:
            raise ValueError(f"Mechanism {mech.mechanism_id!r} is already registered")
        parent_hash = _checked_parent_hash(parent_receipt_hash)
        record_sha256 = mech.sha256()
        mutated = _is_mutated_mechanism(mech)

        if _precertified is not None and not mutated and record_sha256 in _precertified:
            review, cached_lean = _precertified[record_sha256]
            lean_info = copy.deepcopy(cached_lean)
        else:
            review = source_review(mech)
            if mutated:
                parents = {k: m for k, m in self._mechanisms.items() if self._records[k].accepted}
                issues = fault_check_mutation(mech, parents)
                if issues:
                    review = SourceReviewVerdict(False, review.issues + tuple(issues))
            lean_info = _certify_mechanism_lean(mech, review, record_sha256)

        numerical_results = tuple(run_numerical_test(spec) for spec in numerical_tests)
        numerics_ok = all(result["passed"] for result in numerical_results)
        lean_info["numerical_status"] = ("not_run" if not numerical_results else
                                         "passed" if numerics_ok else "failed")

        receipt = registration_receipt(mech, review, lean_info, numerical_results, parent_hash)
        receipt_errors = tuple(self._receipt.verify_receipt(receipt))

        equations_ok = (
            not require_equations
            or effective_verification_tier(mech) == "draft"
            or bool(lean_info["equation_witness_verified"])
        )
        accepted = (
            review.passed
            and lean_info["passed"]
            and numerics_ok
            and equations_ok
            and not receipt_errors
        )
        record = PipelineAcceptanceRecord(
            mechanism_id=mech.mechanism_id,
            record_sha256=record_sha256,
            source_review=review,
            lean_certification=lean_info,
            numerical_results=numerical_results,
            canonical_receipt=receipt,
            accepted=accepted,
        )

        self._mechanisms[mech.mechanism_id] = mech
        self._records[mech.mechanism_id] = record
        self._registration_order.append(mech.mechanism_id)
        self._last_receipt_hash = receipt["receipt_hash"]
        return record

    # ---------------------------------------------------- stage 2+3: chain
    def _compute_chain_result(
        self,
        ids: Tuple[str, ...],
        parent_receipt_hash: Optional[str] = None,
        *,
        initial_state: Optional[Mapping[str, str | int | float]] = None,
        require_equations: bool = True,
    ) -> Dict[str, Any]:
        """Pure chain certification over registered mechanisms (no self mutation)."""
        result: Dict[str, Any] = {
            "chain_id": " -> ".join(ids),
            "mechanisms": list(ids),
            "certified": False,
            "reason": None,
            "chain_certificate_sha256": None,
            "chain_proof": None,
            "lean": None,
            "canonical_receipt": None,
            "receipt_errors": [],
        }

        def _fail(reason: str) -> Dict[str, Any]:
            result["reason"] = reason
            return result

        if len(ids) < 2:
            return _fail("a certified chain requires at least two mechanisms")
        if len(set(ids)) != len(ids):
            return _fail("chain mechanisms must be distinct")
        missing = [mid for mid in ids if mid not in self._records]
        if missing:
            return _fail(f"unregistered mechanisms: {missing}")
        rejected = [mid for mid in ids if not self._records[mid].accepted]
        if rejected:
            if all(
                self._records[mid].source_review.passed
                and self._records[mid].lean_certification.get("status") == "audited_no_lean_binary"
                and all(r["passed"] for r in self._records[mid].numerical_results)
                for mid in rejected
            ):
                return _fail("live Lean verification required")
            return _fail(f"mechanisms failed registration acceptance: {rejected}")

        chain_parent_hash: Optional[str]
        try:
            chain_parent_hash = _checked_parent_hash(parent_receipt_hash)
        except ValueError as exc:
            return _fail(str(exc))

        try:
            proof: CertifiedChainProof = assemble_domain_chain_proof(
                [self._mechanisms[mid] for mid in ids], initial_state=initial_state
            )
        except (KeyError, ValueError, ArithmeticError) as exc:
            return _fail(f"chain proof assembly failed: {exc}")

        lean_code, _lock_sha = generate_chain_reuse_lean(proof)
        lean_result = certify_lean_source(lean_code)
        lean_info = _lean_result_dict(lean_result)

        # The historical chain lemma is conditional. A v2 witness additionally
        # needs a live check of the concrete arithmetic and transfer bindings.
        point = certify_point(proof.point_lean, timeout_seconds=180 if proof.observations else 30)
        result.update(
            scope=proof.scope, bound_certificate_sha256=proof.bound_certificate_sha256,
            point=_lean_result_dict(point), equation_witness_verified=False,
            unresolved_conditions=list(proof.unresolved_conditions),
            opaque_laws=list(proof.opaque_laws), evaluated_laws=list(proof.evaluated_laws),
            opaque_steps=[list(step) for step in proof.opaque_steps],
            model_conflicts=list(proof.model_conflicts),
        )
        registration_hashes = [self._records[mid].canonical_receipt["receipt_hash"] for mid in ids]
        pre_sha256 = chain_parent_hash or sha256_record(
            {"chain_inputs": registration_hashes, "mechanisms": list(ids)}
        )
        post_sha256 = sha256_record(
            {
                "chain_id": proof.chain_id,
                "mechanisms": list(proof.mechanisms),
                "chain_certificate_sha256": proof.certificate_sha256,
                "bound_certificate_sha256": proof.bound_certificate_sha256,
                "scope": proof.scope,
                "point_certificate_sha256": point.certificate_sha256,
                "point_status": point.status,
                "lean_lock_sha256": lean_info["lock_sha256"],
                "lean_status": lean_info["status"],
            }
        )
        receipt = self._receipt.build_receipt(
            layer=RECEIPT_LAYER,
            operation="formalgen_certify_chain",
            pre_sha256=pre_sha256,
            post_sha256=post_sha256,
            parent_receipt_hash=chain_parent_hash or registration_hashes[-1],
            pure_catalytic=(pre_sha256 == post_sha256),
            metadata={
                "pipeline": "formalgen",
                "stage": "compose_discover",
                "chain_id": proof.chain_id,
                "mechanisms": list(proof.mechanisms),
                "chain_certificate_sha256": proof.certificate_sha256,
                "chain_parent_receipt_hashes": registration_hashes,
                "bound_certificate_sha256": proof.bound_certificate_sha256,
                "scope": proof.scope, "point_status": point.status,
                "opaque_laws": list(proof.opaque_laws),
                **({"model_conflicts": list(proof.model_conflicts)} if proof.model_conflicts else {}),
                "unresolved_conditions": list(proof.unresolved_conditions),
                "lean_status": lean_info["status"],
                "lean_lock_sha256": lean_info["lock_sha256"],
                "zero_search_assembled": proof.zero_search_assembled,
                "reused_proof_count": len(proof.reused_proof_ids),
                "combined_assumptions": list(proof.combined_assumptions),
            },
        )
        receipt_errors = list(self._receipt.verify_receipt(receipt))
        reason = None
        if receipt_errors or not lean_result.passed or not point.passed:
            reason = "chain certification failed"
        elif point.status != "lean_kernel_verified" or lean_result.status != "lean_kernel_verified" or any(
            self._records[mid].lean_certification["status"] != "lean_kernel_verified" for mid in ids
        ):
            reason = "live Lean verification required"
        elif proof.model_conflicts:
            reason = " | ".join(proof.model_conflicts)
        elif proof.unresolved_conditions:
            reason = "unresolved domain conditions"
        elif require_equations and proof.scope != "equation_witness":
            reason = "equation witness required: chain contains opaque laws"
        certification_ok = reason is None

        result.update(
            {
                "certified": bool(certification_ok),
                "reason": reason,
                "equation_witness_verified": certification_ok and proof.scope == "equation_witness",
                "computed_output": (dict(proof.exact_states[-1]) if certification_ok
                                    and proof.scope == "equation_witness" else None),
                "chain_certificate_sha256": proof.certificate_sha256,
                "chain_proof": {
                    "morphism_steps": list(proof.morphism_steps),
                    "reused_proof_ids": list(proof.reused_proof_ids),
                    "transfer_witnesses": [dict(w) for w in proof.transfer_witnesses],
                    "exact_transfers": list(proof.exact_transfers),
                    "exact_states": list(proof.exact_states),
                    "interface_steps": list(proof.interface_steps),
                    "observations": list(proof.observations),
                    "bindings": list(proof.bindings),
                    "combined_assumptions": list(proof.combined_assumptions),
                    "final_object": proof.final_object,
                    "zero_search_assembled": proof.zero_search_assembled,
                },
                "lean": lean_info,
                "canonical_receipt": receipt,
                "receipt_errors": receipt_errors,
            }
        )
        return result

    def _record_chain_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        receipt = result.get("canonical_receipt")
        if receipt and receipt.get("receipt_hash"):
            self._last_receipt_hash = receipt["receipt_hash"]
        self._chain_results.append(dict(result))
        return result

    def certify_chain(
        self,
        mechanism_ids: Sequence[str],
        parent_receipt_hash: Optional[str] = None,
        *,
        initial_state: Optional[Mapping[str, str | int | float]] = None,
        require_equations: bool = True,
    ) -> Dict[str, Any]:
        """Check a path at a supplied or declared point and receipt the proof scope."""
        result = self._compute_chain_result(
            tuple(mechanism_ids),
            parent_receipt_hash,
            initial_state=initial_state,
            require_equations=require_equations,
        )
        return self._record_chain_result(result)

    def certify_chains_parallel(
        self,
        chain_paths: Sequence[Sequence[str]],
        *,
        require_equations: bool = True,
        workers: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Certify multiple independent chains concurrently in deterministic input order."""
        results = map_parallel(
            lambda path: self._compute_chain_result(
                tuple(path), require_equations=require_equations
            ),
            list(chain_paths),
            workers=workers,
        )
        return [self._record_chain_result(result) for result in results]

    # -------------------------------------------------------------- reporting
    def summary(self) -> Dict[str, Any]:
        accepted = [mid for mid in self._registration_order if self._records[mid].accepted]
        rejected = {
            mid: {
                "source_review_issues": list(self._records[mid].source_review.issues),
                "lean_passed": bool(self._records[mid].lean_certification.get("passed")),
                "failed_numerical_tests": [
                    result["test_id"]
                    for result in self._records[mid].numerical_results
                    if not result["passed"]
                ],
            }
            for mid in self._registration_order
            if not self._records[mid].accepted
        }
        operator_counts: Dict[str, int] = {}
        lean_status_counts: Dict[str, int] = {}
        tests_run = 0
        tests_passed = 0
        for mid in self._registration_order:
            record = self._records[mid]
            operator = self._mechanisms[mid].mutation_operator or "none"
            operator_counts[operator] = operator_counts.get(operator, 0) + 1
            status = str(record.lean_certification.get("status"))
            lean_status_counts[status] = lean_status_counts.get(status, 0) + 1
            tests_run += len(record.numerical_results)
            tests_passed += sum(1 for r in record.numerical_results if r["passed"])

        certified_chains = [c for c in self._chain_results if c["certified"]]
        return {
            "registered_mechanisms": len(self._registration_order),
            "accepted_mechanisms": len(accepted),
            "accepted_mechanism_ids": accepted,
            "rejected_mechanisms": rejected,
            "mutation_operator_counts": operator_counts,
            "lean_status_counts": lean_status_counts,
            "numerical_tests": {"run": tests_run, "passed": tests_passed},
            "certified_chains": len(certified_chains),
            "failed_chains": len(self._chain_results) - len(certified_chains),
            "chain_ids": [c["chain_id"] for c in certified_chains],
            "last_receipt_hash": self._last_receipt_hash,
        }


def evidence_receipt(mech, mech_path, evidence_sha, mech_receipt_hash, lean_info, results, operation):
    """Bind a canonical evidence digest to one registration."""
    return _load_receipt_module().build_receipt(
        layer=RECEIPT_LAYER,
        operation=operation or f"evidence_{mech.mechanism_id}",
        pre_sha256=mech.sha256(),
        post_sha256=evidence_sha,
        parent_receipt_hash=mech_receipt_hash,
        pure_catalytic=False,
        metadata={
            "producer": "formalgen_evidence",
            "mechanism_id": mech.mechanism_id,
            "mechanism_file": mech_path.name,
            "record_sha256": mech.sha256(),
            "mechanism_receipt_hash": mech_receipt_hash,
            "lean_status": lean_info.get("status"),
            "lean_lock_sha256": lean_info.get("lock_sha256"),
            "numerical_tests_run": len(results),
            "numerical_tests_passed": sum(1 for r in results if r["passed"]),
        },
    )


def certify_mechanism_with_evidence(
    mechanism_json_path: str | Path,
    evidence_payload: Dict[str, Any],
    *,
    numerical_tests: Sequence[NumericalTestSpec] = (),
    upstream_receipt_hash: Optional[str] = None,
    operation: Optional[str] = None,
    fail_on_reject: bool = True,
) -> Dict[str, Any]:
    """One-call Frontier helper: Lean-certify a .mechanism.json and seal a chained evidence receipt.

    Binds ``evidence_payload`` -> ``mechanism_receipt`` (Lean 4 kernel + numerical checks)
    -> optional ``upstream_receipt_hash`` under ``thought.catalytic_receipt.v1`` so frontier
    scripts never emit unchained or mechanism-detached evidence receipts.
    """
    if __package__:
        from .loader import mechanism_from_json
    else:
        from formalgen.loader import mechanism_from_json  # type: ignore[no-redef]

    mech_path = Path(mechanism_json_path).resolve()
    mech = mechanism_from_json(mech_path)
    pipe = FormalGenPipeline()
    rec = pipe.register_mechanism(
        mech,
        numerical_tests=numerical_tests,
        parent_receipt_hash=upstream_receipt_hash,
    )
    if fail_on_reject and (not rec.accepted or rec.lean_certification["status"] != "lean_kernel_verified"):
        raise RuntimeError(
            f"FormalGen certification rejected {mech.mechanism_id!r}: "
            f"source_review={rec.source_review.issues}, "
            f"lean={rec.lean_certification.get('status')}, "
            f"failed_tests={[r['test_id'] for r in rec.numerical_results if not r['passed']]}"
        )

    lab_rec = _load_receipt_module()
    def _normalize_json_keys(obj: Any) -> Any:
        if isinstance(obj, dict):
            normalized: Dict[str, Any] = {}
            for k, v in obj.items():
                sk = k if isinstance(k, str) else str(k)
                if sk in normalized:
                    raise ValueError(f"Duplicate JSON key after string normalization: {sk!r}")
                normalized[sk] = _normalize_json_keys(v)
            return normalized
        if isinstance(obj, list):
            return [_normalize_json_keys(item) for item in obj]
        if isinstance(obj, tuple):
            return tuple(_normalize_json_keys(item) for item in obj)
        return obj

    clean_payload = _normalize_json_keys({
        k: v for k, v in evidence_payload.items() if k not in ("receipt", "formalgen_certification")
    })
    evidence_sha = sha256_record(clean_payload)
    mech_receipt_hash = rec.canonical_receipt["receipt_hash"]
    ev_receipt = evidence_receipt(
        mech, mech_path, evidence_sha, mech_receipt_hash,
        rec.lean_certification, rec.numerical_results, operation,
    )
    ev_errs = lab_rec.verify_receipt(ev_receipt)
    if ev_errs:
        raise RuntimeError(f"Canonical evidence receipt verification failed: {ev_errs}")

    sealed = dict(clean_payload)
    sealed["formalgen_certification"] = {
        "mechanism_id": mech.mechanism_id,
        "mechanism_file": mech_path.name,
        "accepted": rec.accepted,
        "record_sha256": rec.record_sha256,
        "lean_status": rec.lean_certification.get("status"),
        "lean_lock_sha256": rec.lean_certification.get("lock_sha256"),
        "mechanism_receipt_hash": mech_receipt_hash,
        "upstream_receipt_hash": upstream_receipt_hash or "",
        "numerical_results": list(rec.numerical_results),
    }
    sealed["receipt"] = ev_receipt
    return sealed


# ------------------------------------------------------------------- self-test
def _self_test() -> int:
    if __package__:
        from .compositional_graph import CompositionalGraph
        from .mutators import (
            fault_check_mutation,
            mutate_addition,
            mutate_crossover,
            mutate_substitution,
        )
    else:
        from formalgen.compositional_graph import CompositionalGraph  # type: ignore[no-redef]
        from formalgen.mutators import (  # type: ignore[no-redef]
            fault_check_mutation,
            mutate_addition,
            mutate_crossover,
            mutate_substitution,
        )

    def spectrum_field(name: str, label: str) -> FieldSpec:
        return FieldSpec(
            name=name,
            label=label,
            dim=DIM_SPECTRAL,
            math_type="eigen_spectrum",
            lower=0.05,
            upper=0.5,
        )

    probe = MechanismRecord(
        mechanism_id="m1_spectral_probe",
        title="Spectral probe",
        door="FORMALGEN",
        source_ref="self-test://formalgen/spectral_probe",
        objects=(
            ObjectSpec(
                object_id="probe_spec",
                fields=(
                    FieldSpec(
                        name="participation_ratio",
                        label="participation_ratio",
                        dim=DIM_DIMENSIONLESS,
                        math_type="scalar",
                        lower=0.1,
                        upper=0.6,
                    ),
                ),
                witness=(("participation_ratio", 0.3),),
            ),
            ObjectSpec(
                object_id="probe_spectrum",
                fields=(
                    spectrum_field("spectrum_profile", "cumulative_variance_spectrum"),
                    FieldSpec(
                        name="spectral_entropy",
                        label="entropy_gradient",
                        dim=DIM_DIMENSIONLESS,
                        math_type="scalar",
                        lower=0.0,
                        upper=1.0,
                    ),
                ),
                witness=(("spectrum_profile", 0.25), ("spectral_entropy", 0.5)),
            ),
        ),
        morphisms=(
            MorphismSpec(
                morphism_id="m1_spectral_map",
                src="probe_spec",
                dst="probe_spectrum",
                law_expr="out.spectrum_profile = 0.25; out.spectral_entropy = 0.5",
                provenance="source",
                domain_proof_id="proof_m1_spectral_map",
                assumptions=("linear_response_regime",),
            ),
        ),
        entry_object="probe_spec",
        exit_object="probe_spectrum",
        predeclared_test_criteria=("participation ratio within [0.1, 0.6]",),
    )

    fit = MechanismRecord(
        mechanism_id="m2_spectral_decay_fit",
        title="Spectral decay fit",
        door="FORMALGEN",
        source_ref="self-test://formalgen/spectral_decay_fit",
        objects=(
            ObjectSpec(
                object_id="spectrum_in",
                fields=(
                    FieldSpec(
                        name="spectrum",
                        label="cumulative_variance_spectrum",
                        dim=DIM_SPECTRAL,
                        math_type="eigen_spectrum",
                        lower=0.01,
                        upper=0.8,
                    ),
                ),
                witness=(("spectrum", 0.25),),
            ),
            ObjectSpec(
                object_id="decay_report",
                fields=(
                    FieldSpec(
                        name="alpha",
                        label="power_law_alpha",
                        dim=DIM_DIMENSIONLESS,
                        math_type="scalar",
                        lower=1.0,
                        upper=3.0,
                    ),
                ),
                witness=(("alpha", 1.5),),
            ),
        ),
        morphisms=(
            MorphismSpec(
                morphism_id="m2_decay_fit",
                src="spectrum_in",
                dst="decay_report",
                law_expr="out.alpha = 1.5",
                provenance="derived",
                domain_proof_id="proof_m2_decay_fit",
            ),
        ),
        entry_object="spectrum_in",
        exit_object="decay_report",
        predeclared_test_criteria=("fitted decay exponent in [1.0, 3.0]",),
    )

    pipeline = FormalGenPipeline()

    probe_record = pipeline.register_mechanism(
        probe,
        numerical_tests=(
            NumericalTestSpec(
                test_id="probe_participation_ratio",
                description="Participation ratio reproduces the reported 0.30",
                evaluator=lambda: 0.302,
                predicted=0.30,
            ),
        ),
    )
    assert probe_record.accepted, f"probe registration rejected: {probe_record.source_review.issues}"
    assert pipeline.receipt_module.verify_receipt(probe_record.canonical_receipt) == []

    fit_record = pipeline.register_mechanism(
        fit,
        numerical_tests=(
            NumericalTestSpec(
                test_id="fit_decay_exponent",
                description="Decay exponent reproduces the reported -1.50",
                evaluator=lambda: -1.55,
                predicted=-1.50,
            ),
        ),
        parent_receipt_hash=probe_record.canonical_receipt["receipt_hash"],
    )
    assert fit_record.accepted, f"fit registration rejected: {fit_record.source_review.issues}"
    assert (
        fit_record.canonical_receipt["parent_receipt_hash"]
        == probe_record.canonical_receipt["receipt_hash"]
    )

    # Discover: Fig. 5 tiering and zero-search chain enumeration. The reverse
    # pair (M2.entry -> M1.exit) is a typed edge whose required entropy input is
    # unfilled, so only the forward boundary survives into the compositional tier.
    graph = CompositionalGraph([probe, fit])
    benchmark = graph.benchmark_pruning()
    assert benchmark["total_directed_object_pairs"] == 8, benchmark
    assert benchmark["kg_edge_count"] == 2, benchmark
    assert benchmark["typed_edge_count"] == 2, benchmark
    assert benchmark["compositional_edge_count"] == 1, benchmark
    assert abs(benchmark["typing_pruning_fraction"] - 0.75) < 1e-12, benchmark
    assert abs(benchmark["compositional_pruning_fraction"] - 0.875) < 1e-12, benchmark
    assert benchmark["kg_precision"] == 0.5 and benchmark["typed_precision"] == 0.5, benchmark
    assert benchmark["exact_rational_edge_count"] == 1, benchmark

    chains = graph.enumerate_certified_chains(max_length=3, max_chains=50)
    assert chains["total_certified_chains"] == 1, chains
    assert chains["chains_by_length"]["2"] == 1, chains
    assert chains["chains_by_length"]["3"] == 0, chains
    assert chains["sample_chains"][0]["chain_id"] == "m1_spectral_probe -> m2_spectral_decay_fit"

    chain_result = pipeline.certify_chain(("m1_spectral_probe", "m2_spectral_decay_fit"))
    assert chain_result["certified"], chain_result["reason"]
    assert chain_result["receipt_errors"] == []
    assert pipeline.receipt_module.verify_receipt(chain_result["canonical_receipt"]) == []

    # Mutation stage: addition, substitution, crossover, and the fault audit.
    tapped = mutate_addition(
        probe,
        "m1_tapped",
        added_morphism=MorphismSpec(
            morphism_id="m1_entropy_tap",
            src="probe_spectrum",
            dst="entropy_readout",
            law_expr="out.entropy_gradient = in.spectral_entropy",
            provenance="derived",
            domain_proof_id="proof_m1_entropy_tap",
        ),
        extra_objects=(
            ObjectSpec(
                object_id="entropy_readout",
                fields=(
                    FieldSpec(
                        name="entropy_gradient",
                        label="entropy_gradient",
                        dim=DIM_DIMENSIONLESS,
                        math_type="scalar",
                        lower=-1.0,
                        upper=1.0,
                    ),
                ),
                witness=(("entropy_gradient", 0.5),),
            ),
        ),
    )
    assert tapped.mutation_operator == "addition"
    assert tapped.parent_mechanisms == (probe.mechanism_id,)
    assert tapped.exit_object == probe.exit_object
    assert tapped.morphism_map()["m1_spectral_map"].retained_from == probe.mechanism_id
    assert fault_check_mutation(tapped, {probe.mechanism_id: probe}) == []

    tapped_record = pipeline.register_mechanism(
        tapped, parent_receipt_hash=probe_record.canonical_receipt["receipt_hash"]
    )
    assert tapped_record.accepted, tapped_record.source_review.issues

    alternative = mutate_substitution(
        probe,
        "m1_alternative",
        "m1_spectral_map",
        MorphismSpec(
            morphism_id="m1_spectral_map",
            src="probe_spec",
            dst="probe_spectrum",
            law_expr="spectrum_alt(x)",
            provenance="standard",
            domain_proof_id="proof_m1_spectral_map_alt",
        ),
    )
    assert alternative.mutation_operator == "substitution"
    assert fault_check_mutation(alternative, {probe.mechanism_id: probe}) == []
    boundary_violation = False
    try:
        mutate_substitution(
            probe,
            "m1_invalid",
            "m1_spectral_map",
            MorphismSpec(
                morphism_id="m1_wrong_exit",
                src="probe_spec",
                dst="spectrum_in",
                law_expr="x",
                provenance="derived",
                domain_proof_id="proof_m1_wrong_exit",
            ),
        )
    except ValueError:
        boundary_violation = True
    assert boundary_violation, "substitution must reject a changed input/output boundary"

    crossed = mutate_crossover(
        recipient=fit,
        donor=tapped,
        new_mechanism_id="m2_with_entropy_tap",
        donor_morphism_ids=("m1_entropy_tap",),
        entry_map=MorphismSpec(
            morphism_id="x_entry",
            src="decay_report",
            dst="probe_spectrum",
            law_expr="x",
            provenance="derived",
            domain_proof_id="proof_x_entry",
        ),
        exit_map=MorphismSpec(
            morphism_id="x_exit",
            src="entropy_readout",
            dst="decay_report",
            law_expr="x",
            provenance="derived",
            domain_proof_id="proof_x_exit",
        ),
    )
    assert crossed.mutation_operator == "crossover"
    assert crossed.parent_mechanisms == (fit.mechanism_id, tapped.mechanism_id)
    assert (
        fault_check_mutation(
            crossed,
            {fit.mechanism_id: fit, tapped.mechanism_id: tapped, probe.mechanism_id: probe},
        )
        == []
    )
    crossed_ids = {m.morphism_id for m in crossed.morphisms}
    assert crossed_ids >= {"m2_decay_fit", "m1_entropy_tap", "x_entry", "x_exit"}

    for mechanism_id in ("m1_spectral_probe", "m2_spectral_decay_fit", "m1_tapped"):
        record = pipeline.acceptance_record(mechanism_id)
        assert pipeline.receipt_module.verify_receipt(record.canonical_receipt) == []

    tally = pipeline.summary()
    assert tally["registered_mechanisms"] == 3, tally
    assert tally["accepted_mechanisms"] == 3, tally
    assert tally["certified_chains"] == 1, tally
    assert tally["numerical_tests"] == {"run": 2, "passed": 2}, tally

    print(f"pruning={benchmark['typing_pruning_fraction']:.3f} chains={chains['total_certified_chains']}")
    print(f"summary={tally['registered_mechanisms']} accepted, {tally['certified_chains']} chain certified")
    print("FORMALGEN_PIPELINE_SELF_TEST_PASS")
    return 0


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(_self_test())
    print("Run with --self-test to verify the FormalGen pipeline end to end.")
