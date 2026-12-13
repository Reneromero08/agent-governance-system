"""Bind the general omission theorem to the fixed source, live kernel and finite checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict which coordinate changes help the reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite binary response panels, software only
"""
from shared import HOME, archive, check, digest, hashes, mode, read, retain
from formalgen import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock
from verifier import AUDITOR, version

SCORES = "fb5eedea14d423c0cf18a29a59dcb8ddfa5494774cf31c451cf7e27d1aa4a60f"
LOCK = "736fe891fb4793fb6197ad1fc4a84afaafec2ecd5bfd24a50e759f16fb95eea7"


def certify(code):
    skeleton, key = extract_locked_skeleton(code)
    check(key == LOCK and skeleton.count("PROOF_SLOT:") == 4, "Changed theorem")
    check(verify_repair_preserves_lock(skeleton, code)[0], "Changed proof boundary")
    result = certify_lean_source(code, original_locked_source=skeleton)
    expected = ["'Diagnosis.absent' depends on axioms: [propext]"]
    expected += [f"'Diagnosis.{name}' depends on axioms: [propext, Quot.sound]"
                 for name in ("toggle", "omission", "width")]
    check(result.passed and result.status == "lean_kernel_verified" and
          result.compiler_output.splitlines() == expected and result.lock_sha256 == key and
          result.certificate_sha256 == digest(code.encode()), "Omission proof failed")
    return dict(source=result.certificate_sha256, lock=key, status=result.status,
                reports=expected, compiler=version(), auditor=AUDITOR)


def run(write):
    archive()
    table = read("scores.json", SCORES)
    inputs = hashes("Omission.lean", "proof.py", "scores.json")
    receipt = certify((HOME/"Omission.lean").read_text())
    # These counts describe the independent finite audit, outside the theorem.
    audit = dict(subsets=sum(v["subsets"] for v in table["limits"]),
                 one_relation=sum(v["stable"] == 1 for v in table["limits"]),
                 many_relations=sum(v["stable"] > 1 for v in table["limits"]))
    check(audit["one_relation"] == 192 and audit["many_relations"] == 160, "Unexpected scope")
    check(hashes(*inputs) == inputs, "Changed proof inputs")
    evidence = dict(kernel=receipt, finite_audit=audit, hashes=inputs)
    print("Verified omission", retain("proof.json", evidence, write), flush=True)


if __name__ == "__main__":
    run(mode())
