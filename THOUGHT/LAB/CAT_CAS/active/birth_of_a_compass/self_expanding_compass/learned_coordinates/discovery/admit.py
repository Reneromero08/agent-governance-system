"""Require the actual native output, the general proof and the serialized capability to agree.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
import re

from common import HOME, OLD, archive, check, digest, ident, keep, mode, pins, read
from formalgen import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock
from geometry import SCHEMA_HASH, envelope, open_record, transition
from native import Aperture
from pointer import SOURCE
from proof import certify as old_certificate
from verifier import AUDITOR, version
from views import BUDGET, SLOTS

TRAINED = "77d4b27c5f8ae44d49577537a803fc3418302b171c80f987f9a6931f6ff76466"
LOCK = "eaa688fa910e7f14c409120dd4a9e6dd14d01069f7d2c551d3202fd3ea1bbd03"
KIND = "compass.learned_restriction.v1"
RUNTIME = ("common.py", "native.py", "views.py", "search.py", "admit.py", "Aperture.lean",
           "../diagnosis/Omission.lean", "../diagnosis/proof.py", "../../ledger.py", "../../geometry.py")
THEOREMS = ("emitted", "membership", "sound", "smaller", "cover", "exact_family", "feasible")


def certify(source, pattern):
    sealed, key = extract_locked_skeleton(source)
    check(key == LOCK and sealed.count("PROOF_SLOT:") == len(THEOREMS), "Changed statements")
    found = re.findall(r"^def program : Nat := (\d+)$", source, re.MULTILINE)
    check(found == [str(pattern)] and SLOTS == 16, "Unproved neural proposal")
    check(verify_repair_preserves_lock(sealed, source)[0], "Bad proof boundaries")
    r = certify_lean_source(source, original_locked_source=sealed)
    reports = [f"'Aperture.{k}' depends on axioms: " +
               ("[propext]" if k == "emitted" else "[propext, Quot.sound]") for k in THEOREMS]
    check(r.passed and r.status == "lean_kernel_verified" and r.lock_sha256 == LOCK and
          r.certificate_sha256 == digest(source.encode()) and r.compiler_output.splitlines() == reports,
          "Unverified proposal "+str(r.audit_errors)+r.compiler_output[:400])
    prior = old_certificate((OLD/"Omission.lean").read_text())
    return dict(source=r.certificate_sha256, lock=key, compiler=version(), status=r.status,
                reports=reports, auditor=AUDITOR, omission=prior, emitted=pattern)


def encode(c):
    history = []
    previous = {}
    for operation, key in (("detect_conflict", "conflict"), ("fit_native_core", "skill"),
                           ("verify_membership_and_coverage", "certificate")):
        current = dict(previous, **{key: c[key]})
        history.append(transition(previous, current, operation, len(history)))
        previous = current
    return envelope(KIND, c, history, "admit only verified restrictions")


def reopen(raw, expected):
    c = open_record(raw, expected, KIND)
    check(set(c) == {"conflict", "skill", "certificate"} and encode(c) == raw,
          "Noncanonical skill memory")
    skill = c["skill"]
    check(skill["runtime"] == pins(*RUNTIME) and skill["engine"] == SOURCE and
          skill["schema"] == SCHEMA_HASH and skill["budget"] == BUDGET and
          skill["origin"] == TRAINED, "Wrong interpreter")
    model = Aperture.reopen(skill["weights"])
    emitted = model.emit()
    check(emitted == skill["program"], "Failed neural reproduction")
    check(certify((HOME/"Aperture.lean").read_text(), emitted) == c["certificate"],
          "Unbound certificate")
    return emitted


def run(write):
    archive()
    log = read("discovery.json", TRAINED)
    check(log["triggered"] and log["conflicts"] and not log["negative"]["trained"], "No conflict")
    runs = log["runs"]
    improved = sum(r["best"] > r["trained"][0]["score"] for r in runs)
    check(improved >= 3 and len(runs) == 5, "Insufficient replicated improvement")
    best = log["best"]
    chosen = next(r for r in runs if r["seed"] == best["seed"])
    check(ident(best["weights"]) == chosen["core"] and
          chosen["trained"][best["epoch"]]["program"] == best["program"], "Wrong native weights")
    emitted = Aperture.reopen(best["weights"]).emit()
    check(emitted == best["program"], "Native output mismatch")
    certificate = certify((HOME/"Aperture.lean").read_text(), emitted)
    c = dict(conflict=dict(count=len(log["conflicts"]), witness=log["conflicts"][0],
                           trace=ident(log["conflicts"])),
             skill=dict(**best, runtime=pins(*RUNTIME), engine=SOURCE, schema=SCHEMA_HASH,
                        budget=BUDGET, origin=TRAINED, trajectory=chosen["trained"][:best["epoch"]+1]),
             certificate=certificate)
    raw = encode(c)
    check(reopen(raw, digest(raw)) == emitted, "Reload failed")
    key = keep("aperture.holo", raw, write)
    receipt = dict(hashes=pins("discovery.json", "aperture.holo", *RUNTIME), proof=certificate,
                   program=emitted, improved=improved, core=chosen["core"])
    print("Admitted", key, keep("admission.json", receipt, write), flush=True)


if __name__ == "__main__":
    run(mode())
