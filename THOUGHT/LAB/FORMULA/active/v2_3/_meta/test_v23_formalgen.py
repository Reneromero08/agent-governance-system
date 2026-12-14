"""FormalGen integration tests for Living Formula v2.3.

Run from the repository root:

    PYTHONDONTWRITEBYTECODE=1 python3 -m pytest \
        THOUGHT/LAB/FORMULA/active/v2_3/_meta/test_v23_formalgen.py -v

Every test builds a throw-away v2_3 root inside ``tmp_path``, writes real
``*.mechanism.json`` payloads, seals real ``thought.catalytic_receipt.v1``
evidence receipts with ``formalgen.certify_mechanism_with_evidence`` and then
exercises ``validate_verdict.validate``, the ``validate_verdict.py`` CLI,
``generate_index.py`` and ``v23_gate.py``. ASCII only, deterministic.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

THIS_FILE = Path(__file__).resolve()
META_DIR = THIS_FILE.parent
V23_ROOT = META_DIR.parent
LAB_ROOT = V23_ROOT.parents[2]
FORMALGEN_ROOT = LAB_ROOT / "FORMALGEN"

for _import_root in (str(FORMALGEN_ROOT), str(META_DIR)):
    if _import_root not in sys.path:
        sys.path.insert(0, _import_root)

from formalgen.loader import mechanism_to_json  # noqa: E402
from formalgen.pipeline import (  # noqa: E402
    NumericalTestSpec,
    certify_mechanism_with_evidence,
)
from formalgen.schema import (  # noqa: E402
    DimensionVec,
    FieldSpec,
    MechanismRecord,
    MorphismSpec,
    ObjectSpec,
)

import validate_verdict as vv  # noqa: E402

DATE = "2026-01-01"
OMIT = object()
DIM_DIMENSIONLESS = DimensionVec(domain_unit="dimensionless")
DIM_BITS = DimensionVec(domain_unit="bits")
FALSIFIER = (
    "A measured value outside the recorded five percent tolerance refutes "
    "this claim."
)
METHOD = (
    "Register the mechanism with FormalGen and hash-anchor its sealed "
    "evidence receipt."
)

VARIABLES_MD = """# Living Formula v2.3 - Variables Registry

| ID | Name | Units | Description |
|---|---|---|---|
| SIGMA-Q25-1 | sigma | prob | Coherence amplitude derived from hash entropy |
| DF-Q49-1 | Df | dimensionless | Participation ratio of the spectrum |
"""

PREDICTIONS_MD = """# Living Formula v2.3 - Predictions

| ID | Prediction | Question |
|---|---|---|
| P-001 | sigma equals 2 ** -h at the recorded witness state | Q25 |
| P-002 | Df stays inside the recorded participation domain | Q26 |
"""

QUESTIONS_YAML = """# Living Formula v2.3 - test catalog
- id: Q25
  slug: q25_sigma_derivation
  tier: 0
  hypothesis: "sigma is derivable from first principles as sigma = 2 ** -h."
  predecessor: null

- id: Q26
  slug: q26_chain_check
  tier: 3
  hypothesis: "A chained mechanism composes on the coherence_sigma wire."
  predecessor: null
"""


# --------------------------------------------------------------------- helpers
def write_text(path, text):
    """Write UTF-8 text with LF endings, creating parents as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def write_json(path, payload):
    write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_root(tmp_path, name="v2_3"):
    """Create a minimal but schema-valid v2_3 root inside tmp_path."""
    root = Path(tmp_path) / name
    root.mkdir(parents=True, exist_ok=True)
    write_text(root / "VARIABLES.md", VARIABLES_MD)
    write_text(root / "PREDICTIONS.md", PREDICTIONS_MD)
    write_text(root / "_meta" / "questions.yaml", QUESTIONS_YAML)
    return root


def _field(name, label, math_type, lower, upper, dim=DIM_DIMENSIONLESS):
    return FieldSpec(
        name=name,
        label=label,
        dim=dim,
        math_type=math_type,
        lower=lower,
        upper=upper,
    )


def sigma_mechanism():
    """Q25 mechanism: hash entropy -> coherence_sigma exit wire."""
    return MechanismRecord(
        mechanism_id="q25_sigma_derivation",
        title="Sigma derivation from hash entropy",
        door="FORMULA",
        source_ref="THOUGHT/LAB/FORMULA/active/v2_3/q25_sigma_derivation",
        objects=(
            ObjectSpec(
                object_id="sigma_seed",
                fields=(
                    _field("seed_entropy_bits", "entropy_gradient", "scalar",
                           1.0, 16.0, DIM_BITS),
                ),
                witness=(("seed_entropy_bits", 8.0),),
            ),
            ObjectSpec(
                object_id="coherence_wire",
                fields=(
                    _field("coherence_sigma", "coherence_sigma", "probability",
                           0.5, 1.0),
                ),
                witness=(("coherence_sigma", 0.75),),
            ),
        ),
        morphisms=(
            MorphismSpec(
                morphism_id="q25_sigma_map",
                src="sigma_seed",
                dst="coherence_wire",
                law_expr="out.coherence_sigma = 0.75",
                provenance="derived",
                domain_proof_id="proof_q25_sigma_map",
            ),
        ),
        entry_object="sigma_seed",
        exit_object="coherence_wire",
        predeclared_test_criteria=(
            "sigma witness lies inside the recorded coherence domain",
        ),
    )


def chain_mechanism():
    """Q26 mechanism: coherence_sigma intake wire -> Df report exit wire."""
    return MechanismRecord(
        mechanism_id="q26_chain_check",
        title="Chained composition on the coherence_sigma wire",
        door="FORMULA",
        source_ref="THOUGHT/LAB/FORMULA/active/v2_3/q26_chain_check",
        objects=(
            ObjectSpec(
                object_id="sigma_intake",
                fields=(
                    _field("coherence_sigma", "coherence_sigma", "probability",
                           0.4, 0.9),
                ),
                witness=(("coherence_sigma", 0.75),),
            ),
            ObjectSpec(
                object_id="df_report",
                fields=(
                    _field("df_value", "participation_ratio", "scalar",
                           0.1, 0.9),
                ),
                witness=(("df_value", 0.5),),
            ),
        ),
        morphisms=(
            MorphismSpec(
                morphism_id="q26_chain_map",
                src="sigma_intake",
                dst="df_report",
                law_expr="out.df_value = 0.5",
                provenance="derived",
                domain_proof_id="proof_q26_chain_map",
            ),
        ),
        entry_object="sigma_intake",
        exit_object="df_report",
        predeclared_test_criteria=(
            "Df witness lies inside the recorded participation domain",
        ),
    )


def seal_evidence(mech_path, evidence_path, value, test_id,
                  upstream_receipt_hash=None):
    """Seal a real chained receipt and write it to evidence_path."""
    sealed = certify_mechanism_with_evidence(
        mech_path,
        {"test_id": test_id, "value": value},
        numerical_tests=(
            NumericalTestSpec(
                test_id=test_id,
                description="Reproduce the recorded %s witness value" % test_id,
                evaluator=lambda: value,
                predicted=value,
            ),
        ),
        upstream_receipt_hash=upstream_receipt_hash,
    )
    write_json(evidence_path, sealed)
    return sealed


def build_question(root, slug, question, mech, evidence_name, value, test_id,
                   upstream_receipt_hash=None, mechanisms_in_dir=()):
    """Write a mechanism file plus sealed evidence for one question dir."""
    qdir = Path(root) / slug
    qdir.mkdir(parents=True, exist_ok=True)
    mech_path = qdir / ("%s.mechanism.json" % slug)
    write_text(mech_path, mechanism_to_json(mech))
    for extra in mechanisms_in_dir:
        write_text(qdir / ("%s.mechanism.json" % extra.mechanism_id),
                   mechanism_to_json(extra))
    evidence_path = qdir / "results" / evidence_name
    sealed = seal_evidence(mech_path, evidence_path, value, test_id,
                           upstream_receipt_hash=upstream_receipt_hash)
    return {
        "dir": qdir,
        "mech": mech_path,
        "sealed": sealed,
        "evidence_rel": evidence_path.relative_to(qdir).as_posix(),
        "evidence_sha": sha256_file(evidence_path),
        "evidence_path": evidence_path,
    }


def write_verdict(
    qdir,
    *,
    question,
    evidence,
    status="VERIFIED",
    claim_status=None,
    verification="primed",
    registry_ids=("SIGMA-Q25-1",),
    prediction_ids=("P-001",),
    key_result="sigma_witness=0.75",
    formalgen_mechanism=OMIT,
    formalgen_receipt_sha256=OMIT,
    formalgen_lean_lock_sha256=OMIT,
):
    """Write a schema-valid VERDICT.md and return its path."""
    qdir = Path(qdir)
    slug = qdir.name
    claim_status = claim_status or status
    evidence = list(evidence)

    lines = [
        "---",
        "schema: verdict/v2",
        "question: %s" % question,
        "slug: %s" % slug,
        "date: %s" % DATE,
        "status: %s" % status,
        "verification: %s" % verification,
        "packet_sha256: null",
        "predecessor: null",
        "method_summary: %s" % METHOD,
        "registry_ids:",
    ]
    lines.extend("  - %s" % rid for rid in registry_ids)
    lines.append("prediction_ids:")
    lines.extend("  - %s" % pid for pid in prediction_ids)
    lines.extend([
        "claims:",
        "  - id: C1",
        "    text: The recorded witness value is reproduced within tolerance.",
        "    status: %s" % claim_status,
        "    falsifier: %s" % FALSIFIER,
        "    key_results:",
        "      - %s" % key_result,
        "    evidence:",
    ])
    lines.extend("      - %s" % rel for rel, _digest in evidence)
    lines.append("evidence_manifest:")
    for rel, digest in evidence:
        lines.append("  - path: %s" % rel)
        lines.append("    sha256: %s" % digest)
    lines.extend([
        "verifications:",
        "  - date: %s" % DATE,
        "    mode: primed",
        "    result: UNREFUTED",
    ])
    for key, value in (
        ("formalgen_mechanism", formalgen_mechanism),
        ("formalgen_receipt_sha256", formalgen_receipt_sha256),
        ("formalgen_lean_lock_sha256", formalgen_lean_lock_sha256),
    ):
        if value is OMIT:
            continue
        lines.append("%s: %s" % (key, "null" if value is None else value))
    lines.append("---")
    lines.extend([
        "",
        "# %s - FormalGen integration fixture" % slug,
        "",
        "## Hypothesis",
        "",
        "The mechanism reproduces its predeclared witness value.",
        "",
        "## Claims",
        "",
        "- C1: The recorded witness value is reproduced within tolerance.",
        "",
        "## Method",
        "",
        METHOD,
        "",
        "## Results",
        "",
        "%s reproduced by the sealed mechanism test." % key_result,
        "",
        "## Status",
        "",
        "**Status:** %s" % status,
        "",
        "## Provenance",
        "",
        "Sealed with formalgen.certify_mechanism_with_evidence and anchored in "
        "evidence_manifest.",
        "",
    ])
    vpath = qdir / "VERDICT.md"
    write_text(vpath, "\n".join(lines))
    return vpath


def formalgen_kwargs(built):
    """VERDICT keywords that bind a question to its sealed mechanism."""
    cert = built["sealed"]["formalgen_certification"]
    return {
        "formalgen_mechanism": built["mech"].name,
        "formalgen_receipt_sha256": built["sealed"]["receipt"]["receipt_hash"],
        "formalgen_lean_lock_sha256": cert["lean_lock_sha256"],
    }


def evidence_pairs(built):
    return [(built["evidence_rel"], built["evidence_sha"])]


def codes(errors):
    return [code for code, _detail in errors]


def run_cli(args, cwd=None, timeout=900):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable] + [str(arg) for arg in args],
        cwd=str(cwd or V23_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


# ----------------------------------------------------------------------- tests
def test_valid_verified_verdict_with_formalgen_passes_live_lean(tmp_path):
    root = make_root(tmp_path)
    built = build_question(
        root, "q25_sigma_derivation", "Q25", sigma_mechanism(),
        "evidence_q25.json", 0.75, "sigma_witness",
        upstream_receipt_hash="0" * 64,
    )
    kwargs = formalgen_kwargs(built)
    vpath = write_verdict(
        built["dir"], question="Q25", evidence=evidence_pairs(built), **kwargs
    )

    cert = built["sealed"]["formalgen_certification"]
    assert cert["accepted"] is True
    assert cert["lean_status"] in ("lean_kernel_verified",
                                   "audited_no_lean_binary")
    assert cert["mechanism_id"] == "q25_sigma_derivation"
    assert cert["upstream_receipt_hash"] == "0" * 64
    assert built["sealed"]["receipt"]["parent_receipt_hash"] == \
        cert["mechanism_receipt_hash"]

    assert vv.validate(vpath, root, require_formalgen=True) == []

    proc = run_cli(
        [META_DIR / "validate_verdict.py", vpath, "--root", root,
         "--require-formalgen"]
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""


def test_missing_formalgen_fields_backwards_compat_vs_required(tmp_path):
    root = make_root(tmp_path)
    built = build_question(
        root, "q25_sigma_derivation", "Q25", sigma_mechanism(),
        "evidence_q25.json", 0.75, "sigma_witness",
    )
    vpath = write_verdict(
        built["dir"], question="Q25", evidence=evidence_pairs(built)
    )

    assert vv.validate(vpath, root, require_formalgen=False) == []

    errors = vv.validate(vpath, root, require_formalgen=True)
    assert codes(errors).count("E_FORMALGEN_REQUIRED") == 2
    details = " ".join(detail for _code, detail in errors)
    assert "formalgen_mechanism" in details
    assert "formalgen_receipt_sha256" in details


def test_falsified_verdict_allowed_without_formalgen_under_require(tmp_path):
    root = make_root(tmp_path)
    built = build_question(
        root, "q25_sigma_derivation", "Q25", sigma_mechanism(),
        "evidence_q25.json", 0.75, "sigma_witness",
    )
    vpath = write_verdict(
        built["dir"],
        question="Q25",
        evidence=evidence_pairs(built),
        status="FALSIFIED",
        claim_status="FALSIFIED",
        formalgen_mechanism=None,
        formalgen_receipt_sha256=None,
    )

    assert vv.validate(vpath, root, require_formalgen=True) == []


def test_formalgen_path_traversal_and_suffix_rejected(tmp_path):
    root = make_root(tmp_path)
    built = build_question(
        root, "q25_sigma_derivation", "Q25", sigma_mechanism(),
        "evidence_q25.json", 0.75, "sigma_witness",
    )
    bad_values = (
        "../escape.mechanism.json",
        "not_a_mech.json",
        "/abs/path.mechanism.json",
    )
    for bad in bad_values:
        vpath = write_verdict(
            built["dir"],
            question="Q25",
            evidence=evidence_pairs(built),
            formalgen_mechanism=bad,
        )
        errors = vv.validate(vpath, root, require_formalgen=False)
        assert "E_FORMALGEN_PATH" in codes(errors), (bad, errors)


def test_formalgen_missing_mechanism_file(tmp_path):
    root = make_root(tmp_path)
    built = build_question(
        root, "q25_sigma_derivation", "Q25", sigma_mechanism(),
        "evidence_q25.json", 0.75, "sigma_witness",
    )
    vpath = write_verdict(
        built["dir"],
        question="Q25",
        evidence=evidence_pairs(built),
        formalgen_mechanism="q25_missing.mechanism.json",
    )
    errors = vv.validate(vpath, root, require_formalgen=False)
    assert "E_FORMALGEN_MISSING" in codes(errors), errors


def test_formalgen_invalid_mechanism_and_lock_mismatch(tmp_path):
    root = make_root(tmp_path)
    built = build_question(
        root, "q25_sigma_derivation", "Q25", sigma_mechanism(),
        "evidence_q25.json", 0.75, "sigma_witness",
    )
    kwargs = formalgen_kwargs(built)

    # 1. Unparseable mechanism JSON is rejected by the strict loader.
    mech_text = built["mech"].read_text(encoding="utf-8")
    write_text(built["mech"], "{not valid json\n")
    vpath = write_verdict(
        built["dir"],
        question="Q25",
        evidence=evidence_pairs(built),
        formalgen_mechanism=built["mech"].name,
    )
    errors = vv.validate(vpath, root, require_formalgen=False)
    assert "E_FORMALGEN_LEAN" in codes(errors), errors

    # 2. Structurally valid JSON without any recorded domain is rejected.
    stripped = sigma_mechanism().to_dict()
    for obj in stripped["objects"]:
        for field in obj["fields"]:
            field["lower"] = None
            field["upper"] = None
            field["strict_lower"] = False
            field["strict_upper"] = False
    write_text(built["mech"], json.dumps(stripped, indent=2, sort_keys=True))
    errors = vv.validate(vpath, root, require_formalgen=False)
    assert "E_FORMALGEN_LEAN" in codes(errors), errors

    # 3. Valid mechanism with a wrong 64-hex Lean lock digest.
    write_text(built["mech"], mech_text)
    vpath = write_verdict(
        built["dir"],
        question="Q25",
        evidence=evidence_pairs(built),
        formalgen_mechanism=kwargs["formalgen_mechanism"],
        formalgen_receipt_sha256=kwargs["formalgen_receipt_sha256"],
        formalgen_lean_lock_sha256="ab" * 32,
    )
    errors = vv.validate(vpath, root, require_formalgen=False)
    assert "E_FORMALGEN_LEAN" in codes(errors), errors

    # 4. A Lean lock without any mechanism is incoherent.
    vpath = write_verdict(
        built["dir"],
        question="Q25",
        evidence=evidence_pairs(built),
        formalgen_mechanism=None,
        formalgen_lean_lock_sha256="cd" * 32,
    )
    errors = vv.validate(vpath, root, require_formalgen=False)
    assert "E_FORMALGEN_LEAN" in codes(errors), errors


def test_formalgen_unchained_or_mismatched_receipt_rejected(tmp_path):
    # 1. Unchained receipt (empty parent) after a manifest hash refresh.
    root = make_root(tmp_path, name="unchained")
    built = build_question(
        root, "q25_sigma_derivation", "Q25", sigma_mechanism(),
        "evidence_q25.json", 0.75, "sigma_witness",
    )
    sealed = json.loads(built["evidence_path"].read_text(encoding="utf-8"))
    sealed["receipt"]["parent_receipt_hash"] = ""
    write_json(built["evidence_path"], sealed)
    tampered_sha = sha256_file(built["evidence_path"])

    vpath = write_verdict(
        built["dir"],
        question="Q25",
        evidence=[(built["evidence_rel"], tampered_sha)],
        formalgen_mechanism=built["mech"].name,
        formalgen_receipt_sha256=sealed["receipt"]["receipt_hash"],
    )
    errors = vv.validate(vpath, root, require_formalgen=False)
    assert "E_FORMALGEN_RECEIPT" in codes(errors), errors

    # 2. Valid sealed evidence but a mismatched 64-hex receipt digest.
    root = make_root(tmp_path, name="mismatched")
    built = build_question(
        root, "q25_sigma_derivation", "Q25", sigma_mechanism(),
        "evidence_q25.json", 0.75, "sigma_witness",
    )
    vpath = write_verdict(
        built["dir"],
        question="Q25",
        evidence=evidence_pairs(built),
        formalgen_mechanism=built["mech"].name,
        formalgen_receipt_sha256="f" * 64,
    )
    errors = vv.validate(vpath, root, require_formalgen=False)
    assert "E_FORMALGEN_RECEIPT" in codes(errors), errors


def test_formalgen_receipt_mechanism_mismatch_rejected(tmp_path):
    root = make_root(tmp_path)
    built = build_question(
        root, "q25_sigma_derivation", "Q25", sigma_mechanism(),
        "evidence_q25.json", 0.75, "sigma_witness",
        mechanisms_in_dir=(chain_mechanism(),),
    )
    other_mech_path = built["dir"] / "q26_chain_check.mechanism.json"
    other_evidence = built["dir"] / "results" / "evidence_q26.json"
    other_sealed = seal_evidence(
        other_mech_path, other_evidence, 0.5, "df_witness"
    )
    assert other_sealed["formalgen_certification"]["mechanism_id"] == \
        "q26_chain_check"

    vpath = write_verdict(
        built["dir"],
        question="Q25",
        evidence=[
            (built["evidence_rel"], built["evidence_sha"]),
            ("results/evidence_q26.json", sha256_file(other_evidence)),
        ],
        formalgen_mechanism=built["mech"].name,
        formalgen_receipt_sha256=other_sealed["receipt"]["receipt_hash"],
    )
    errors = vv.validate(vpath, root, require_formalgen=False)
    receipt_errors = [
        detail for code, detail in errors if code == "E_FORMALGEN_RECEIPT"
    ]
    assert receipt_errors, errors
    assert any("bound to mechanism" in detail for detail in receipt_errors), \
        receipt_errors


def test_v23_gate_passes_live_repo_and_two_question_strict_chain(tmp_path):
    live = run_cli([META_DIR / "v23_gate.py"], cwd=V23_ROOT)
    assert live.returncode == 0, live.stdout + live.stderr
    assert "[v23_gate] OK" in live.stdout

    root = make_root(tmp_path)
    q25 = build_question(
        root, "q25_sigma_derivation", "Q25", sigma_mechanism(),
        "evidence_q25.json", 0.75, "sigma_witness",
        upstream_receipt_hash="0" * 64,
    )
    write_verdict(
        q25["dir"], question="Q25", evidence=evidence_pairs(q25),
        **formalgen_kwargs(q25)
    )

    q26 = build_question(
        root, "q26_chain_check", "Q26", chain_mechanism(),
        "evidence_q26.json", 0.5, "df_witness",
        upstream_receipt_hash=q25["sealed"]["receipt"]["receipt_hash"],
    )
    assert q26["sealed"]["formalgen_certification"]["upstream_receipt_hash"] \
        == q25["sealed"]["receipt"]["receipt_hash"]
    assert q26["sealed"]["receipt"]["parent_receipt_hash"] != ""
    write_verdict(
        q26["dir"], question="Q26", evidence=evidence_pairs(q26),
        registry_ids=("SIGMA-Q25-1", "DF-Q49-1"),
        prediction_ids=("P-001", "P-002"),
        key_result="df_witness=0.5",
        **formalgen_kwargs(q26)
    )

    for vpath in (q25["dir"] / "VERDICT.md", q26["dir"] / "VERDICT.md"):
        assert vv.validate(vpath, root, require_formalgen=True) == []

    index = run_cli([META_DIR / "generate_index.py", "--root", root])
    assert index.returncode == 0, index.stderr
    assert (root / "INDEX.md").is_file()

    gate = run_cli([META_DIR / "v23_gate.py", "--root", root,
                    "--skip-fixtures"])
    assert gate.returncode == 0, gate.stdout + gate.stderr
    assert "formalgen_audit(mechs=2)" in gate.stdout
    assert "PASS (strict)" in gate.stdout
