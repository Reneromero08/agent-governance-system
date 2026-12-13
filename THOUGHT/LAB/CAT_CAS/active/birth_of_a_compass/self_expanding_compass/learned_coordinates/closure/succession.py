"""Certify the emitted table without fitting the proof to the result, then embed both skills.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from origin import (BUDGET, HERE, PARENT_PIN, WIDTH, check, digest, ident, pins)
from admit import reopen as reopen_parent
from formalgen import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock
from geometry import SCHEMA_HASH, envelope, open_record, transition
from native import Aperture
from pointer import SOURCE
from verifier import AUDITOR, version

KIND = "compass.completion.v1"
RUNTIME = ("origin.py", "compose.py", "succession.py", "successor.py", "Rule.lean",
           "../discovery/cold.py", "../../verifier.py")
TEMPLATE = "270344259bac37efb9d6d930d71191e89a041f683f454d1b9852ab80c681b27d"


def source(program):
    check(type(program) is int and 0 <= program < 65536, "Not a table")
    raw = (HERE/"Rule.lean").read_bytes()
    marker = "def program : Nat := 0"
    text = raw.decode()
    check(digest(raw) == TEMPLATE and text.count(marker) == 1, "Altered proof template")
    return text.replace(marker, f"def program : Nat := {program}")


def prove(program):
    code = source(program)
    skeleton, lock = extract_locked_skeleton(code)
    check(skeleton.count("PROOF_SLOT:") == 5 and
          verify_repair_preserves_lock(skeleton, code)[0], "Wrong proof skeleton")
    r = certify_lean_source(code, original_locked_source=skeleton)
    expected = [f"'Closure.{name}' depends on axioms: [propext]"
                for name in ("law", "fold", "preserves")]
    expected += [f"'Closure.{name}' depends on axioms: [propext, Classical.choice, Quot.sound]"
                 for name in ("complete", "minimal")]
    check(r.passed and r.status == "lean_kernel_verified" and r.lock_sha256 == lock and
          digest(code.encode()) == r.certificate_sha256 and r.compiler_output.splitlines() == expected,
          "No valid proof for this rule "+str(r.audit_errors)+r.compiler_output[:500])
    return dict(program=program, source=r.certificate_sha256, template=TEMPLATE,
                lock=lock, reports=expected, compiler=version(), auditor=AUDITOR, status=r.status)


def encode(c):
    history, prior = [], {}
    for name, operation in (("parent", "restore_aperture"), ("trigger", "test_relabeling"),
                            ("child", "fit_from_parent_leaves"), ("certificate", "verify_composition")):
        state = dict(prior, **{name: c[name]})
        history.append(transition(prior, state, operation, len(history)))
        prior = state
    check(prior == c, "Unexpected packet fields")
    return envelope(KIND, c, history, "release only a verified full family")


def promote(parent, training, trace_hash):
    check(digest(parent) == PARENT_PIN and training["observation"]["faults"] and
          training["trained"] == len(training["runs"]) == 5 and not training["quiet"]["trained"],
          "No isolated failure")
    check(sum(r["best"] > r["initial"] for r in training["runs"]) >= 3, "No repeatable gain")
    best = training["selected"]
    r = min(training["runs"], key=lambda x: (-x["best"], x["epoch"], x["seed"]))
    check(r["core"] == ident(best["weights"]) and r["program"] == best["program"] and
          (r["best"], r["epoch"], r["seed"]) == (best["score"], best["epoch"], best["seed"]),
          "Bad selection")
    emitted = Aperture.reopen(best["weights"]).emit()
    check(emitted == best["program"], "New checkpoint changed")
    child = dict(**best, practice=ident(training["practice"]), log=trace_hash, engine=SOURCE,
                 schema=SCHEMA_HASH, runtime=pins(*RUNTIME), budget=BUDGET, width=WIDTH,
                 path=r["trace"][:best["epoch"]+1])
    return encode(dict(parent=parent.decode("ascii"), trigger=training["observation"],
                       child=child, certificate=prove(emitted)))


def reopen(raw, pin):
    c = open_record(raw, pin, KIND)
    check(encode(c) == raw, "Noncanonical successor")
    pattern = reopen_parent(c["parent"].encode("ascii"), PARENT_PIN)
    child = c["child"]
    check(child["engine"] == SOURCE and child["schema"] == SCHEMA_HASH and
          child["runtime"] == pins(*RUNTIME) and (child["budget"], child["width"]) == (BUDGET, WIDTH),
          "Wrong interpreter")
    emitted = Aperture.reopen(child["weights"]).emit()
    check(emitted == child["program"] == child["path"][-1]["program"] and
          prove(emitted) == c["certificate"], "Unverified descendant")
    return pattern, emitted
