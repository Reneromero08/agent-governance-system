"""Bind the learned price forecast and search order to a reversible native candidate.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover search policies by editing inherited weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated finite paid support queries
"""
from lineage import (BASE, OLD, PARENT, check, checked, decode, digest, ident, mode, pack, pins,
                     predecessor, retain)
from search_policy.editor import infer, parameter_changes
from formalgen import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock
from geometry import SCHEMA_HASH, envelope, open_record, transition
from pointer import SOURCE
from verifier import AUDITOR, version

TRAINING = "c3a4cd9eb9129e8f8eaff4b3ee926b6821514a7956fdb741bc1d7d3a7b3a3252"
PROOF = "66012dd373f35e71561c29f5a792e32c0bb4bfb5395a5c05448783590451fca7"
KIND = "compass.search_policy.v1"
FILES = ("checkpoint.py", "remote.py", "lineage.py", "agenda.py", "editor.py", "Dispatch.lean",
         "../learned_coordinates/closure/succession.py", "../learned_coordinates/closure/compose.py")


def certify(policy):
    src = (BASE/"Dispatch.lean").read_text()
    forecast, order = policy
    check(digest(src.encode()) == PROOF and sorted(order) == list(range(16))
          and f"def tariff : Nat := {forecast}\n" in src and
          f"def order : List Nat := {order}\n" in src, "Uncertified policy")
    skeleton, key = extract_locked_skeleton(src)
    check(skeleton.count("PROOF_SLOT:") == 4 and verify_repair_preserves_lock(skeleton, src)[0],
          "Unbound proof")
    r = certify_lean_source(src, original_locked_source=skeleton)
    reports = [f"'Dispatch.{name}' depends on axioms: [{deps}]" for name, deps in (
        ("dispatch", "propext, Quot.sound"), ("phase", "propext"),
        ("allowance", "propext, Quot.sound"), ("covered", "propext, Classical.choice, Quot.sound"))]
    check(r.passed and r.status == "lean_kernel_verified" and r.certificate_sha256 == PROOF and
          r.lock_sha256 == key and r.compiler_output.splitlines() == reports,
          "Proof missing "+str(r.audit_errors)+r.compiler_output[:500])
    return dict(status=r.status, lock=key, source=PROOF, reports=reports, auditor=AUDITOR, lean=version())


def encode(c):
    state, history = {}, []
    for field, action in (("previous", "retain_parent"), ("feedback", "diagnose_search"),
                          ("proposal", "change_inherited_weights"), ("proof", "verify_dispatch")):
        new = dict(state, **{field: c[field]})
        history.append(transition(state, new, action, len(history)))
        state = new
    check(state == c, "Unrecognized fields")
    return envelope(KIND, state, history, "publish only complete verified families")


def reopen(raw, pin):
    c = open_record(raw, pin, KIND)
    check(encode(c) == raw, "Noncanonical checkpoint")
    pattern, keep, old = predecessor(c["previous"].encode())
    p = c["proposal"]
    check(p["interpreter"] == pins(*FILES) and p["engine"] == SOURCE and p["schema"] == SCHEMA_HASH
          and p["training"] == TRAINING and p["start"] == ident(old)
          and parameter_changes(old, p["weights"]) == p["changes"], "Different lineage")
    policy = infer(p["weights"], keep)
    check(list(policy) == p["policy"] and certify(policy) == c["proof"], "Policy drift")
    return pattern, keep, policy


def run(write):
    log = checked("training.json", TRAINING)
    incumbent = log["scores"]
    best = log["selected"]
    ranked = sorted(log["runs"], key=lambda r: (r["score"], -r["step"], -r["seed"]), reverse=True)
    gains = sum(r["score"][0] > max(incumbent[k][0] for k in ("frozen", "collector")) for r in ranked)
    winner = ranked[0]
    check(log["trigger"] and not log["quiet"]["fits"] and gains >= 3 and
          all(best[k] == winner[k] for k in ("step", "score", "seed", "policy")) and
          ident(best["weights"]) == winner["weights"], "Unqualified candidate")
    changes = winner["adaptive"]["changes"]
    check(any(k.startswith("core.") and v for k, v in changes.items()), "Core unchanged")
    proof = certify(best["policy"])
    proposal = dict(**best, start=log["initial"], training=TRAINING, engine=SOURCE, schema=SCHEMA_HASH,
                    changes=changes, interpreter=pins(*FILES),
                    route=winner["adaptive"]["trajectory"][:best["step"]+1])
    raw = encode(dict(previous=(OLD/"successor.holo").read_text(), feedback=log["feedback"],
                      proposal=proposal, proof=proof))
    p, k, strategy = reopen(raw, digest(raw))
    check((p, k) == (log["pattern"], log["combination"]), "Forgot inherited tool")
    pin = retain("candidate.holo", raw, write)
    receipt = dict(parent=PARENT, policy=strategy, inherited=[p, k], changes=changes,
                   gains=gains, proof=proof, hashes=pins(*FILES, "training.json", "candidate.holo"))
    print("Candidate", pin, retain("candidate.json", receipt, write), flush=True)


if __name__ == "__main__":
    run(mode())
