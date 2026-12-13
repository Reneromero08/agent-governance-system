"""Bind the second rule and verified downstream measurements through two exact FormalGen records.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
import json

import numpy as np

from origin import HERE, PARENT_PIN, archive, check, decode, digest, filehash, ident, mode, pins, retain
from closure.ask import PIN
from closure.compare import ADMITTED
from judgment import ANSWERS, groups
from exhaustive import enumerate_all
from succession import reopen
from formalgen import FormalGenPipeline, NumericalTestSpec, certify_mechanism_with_evidence
from formalgen.loader import mechanism_from_json
from formalgen.paired import audit_pair, check_pair

SCORES = "7dc37518cd9d107cc3ac8dfa0bf2f8bfc82d45eaf63c0ff4934ea206d0a2a89e"
IDS = ("compass_recombine", "compass_complete")
FILES = [HERE/(k+".mechanism.json") for k in IDS]


def read(name, key):
    raw = (HERE/name).read_bytes()
    check(digest(raw) == key, "Wrong checkpoint "+name)
    rec = decode(raw)
    check(rec["hashes"] == pins(*rec["hashes"]), "Mismatched dependencies of "+name)
    return rec


def artifacts(*names):
    paths = [(HERE/k).resolve() for k in names]
    return {str(path.relative_to(HERE.parents[2])): filehash(path) for path in paths}


def measure():
    archive()
    approval = read("admission.json", ADMITTED)
    training = read("training.json", approval["hashes"]["training.json"])
    pattern, code = reopen((HERE/"successor.holo").read_bytes(), PIN)
    check(approval["parent"] == PARENT_PIN and code == training["selected"]["program"] ==
          approval["program"] and pattern == training["pattern"], "Disconnected lineage")
    table = read("answers.json", ANSWERS)
    scores = read("scores.json", SCORES)
    check(table["restart"]["warm"] == table["restart"]["cold"] ==
          ident([p["active"] for p in table["records"]]), "Disconnected restart")
    data = groups(scores["panels"])
    check(data == scores["groups"] and len(table["records"]) == len(scores["panels"]), "Count drift")
    for p, q in zip(scores["panels"], table["records"], strict=True):
        check(p["complete"] == {k: r["complete"] for k, r in q.items()} and
              p["recovered"] == len(q["active"]["family"]) and
              all(p["ranks"][k] == q[k]["ranks"] for k in p["ranks"]), "Changed observation")
    fresh = data["fresh"]
    faults = training["observation"]["faults"]
    repaired = sum(scores["panels"][f["index"]]["complete"]["direct"] for f in faults)
    x = dict(faults=len(faults), runs=len(training["runs"]), pairs=len(training["practice"]))
    y = dict(rule=code, improved=sum(r["best"] > r["initial"] for r in training["runs"]),
             practice_hits=training["selected"]["score"], repaired=repaired,
             panels=fresh["panels"], minimal=fresh["minimal"])
    # Recount actual disagreements from the frozen publications and calibration.
    errors = decisions = 0
    for s, p in zip(table["fresh"], table["records"][table["development"]:], strict=True):
        possible = enumerate_all(s["response"])[-1]
        available = np.arange(len(possible), dtype=np.int32)
        predicted = np.zeros_like(possible)
        for w in p["active"]["words"]:
            mask = sum(1 << j for j in w)
            predicted |= available & mask == mask
        errors += int(np.count_nonzero(predicted != possible))
        decisions += len(possible)
    check(decisions == fresh["decisions"], "Missing availability tests")
    wins = fresh["complete"]
    z = dict(original=wins["parent"], direct=wins["direct"], active=wins["active"],
             exact=wins["elimination"], recovered=fresh["recovered"], decisions=fresh["decisions"],
             errors=errors,
             parent_ranks=fresh["ranks"]["parent"], active_ranks=fresh["ranks"]["active"])
    first = artifacts(*approval["hashes"], *training["hashes"], "admission.json", "answers.json",
                      "scores.json", "proofchain.py")
    last = artifacts(*table["hashes"], *scores["hashes"], "scores.json", "proofchain.py")
    return [x, y, z], [first, last]


def encode(x):
    return (json.dumps(x, indent=2, sort_keys=True, allow_nan=False)+"\n").encode("ascii")


def issue(write):
    states, files = measure()
    mechanisms = [mechanism_from_json(f) for f in FILES]
    receipts = []
    for i, (path, mechanism) in enumerate(zip(FILES, mechanisms, strict=True)):
        a, b = states[i:i+2]
        entry = mechanism.object_map()[mechanism.entry_object]
        target = mechanism.object_map()[mechanism.exit_object]
        check(dict(entry.witness) == a and dict(target.witness) == b, "Wrong point")
        tests = [NumericalTestSpec(k, "Replay "+k, lambda k=k: b[k], v, rel_tol=0)
                 for k, v in target.witness]
        receipts.append(certify_mechanism_with_evidence(
            path, dict(inputs=a, metrics=b, compass_files_sha256=files[i]), numerical_tests=tests,
            upstream_receipt_hash=receipts[0]["receipt"]["receipt_hash"] if i else None))
    check_pair(FILES, mechanisms, receipts)
    for mid, record in zip(IDS, receipts, strict=True):
        key = retain("evidence_"+mid+".json", encode(record), write)
        print(mid, key, record["formalgen_certification"]["record_sha256"], flush=True)
    return states, mechanisms


def run(write):
    states, models = issue(write)
    pipe = FormalGenPipeline()
    for model in models:
        receipt = pipe.register_mechanism(model)
        check(receipt.accepted and receipt.lean_certification["point_status"] == "lean_kernel_verified",
              "No verified point")
    result = pipe.certify_chain(list(IDS))
    check(result["certified"] and result["scope"] == "equation_witness" and
          result["equation_witness_verified"] and not result["opaque_steps"] and
          not result["unresolved_conditions"] and not result.get("model_conflicts") and
          not result["receipt_errors"] and result["lean"]["status"] == result["point"]["status"] ==
          "lean_kernel_verified", "Broken chain "+str(result["reason"]))
    proof = result["chain_proof"]
    x, y, z = ({k: str(v) for k, v in s.items()} for s in states)
    check(proof["exact_states"] == [x, y, y, z] and result["computed_output"] == z and
          proof["bindings"] == [tuple((k, k) for k in y)] and not proof["interface_steps"] and
          proof["exact_transfers"] == [{"d:"+k: v for k, v in y.items()}], "Transfer mismatch")
    obs = proof["observations"]
    check([o["theorem"] for o in obs] == ["Closure.preserves", "Closure.minimal"] and
          [o["evidence_sha256"] for o in obs] ==
          [filehash(HERE/("evidence_"+mid+".json")) for mid in IDS], "Wrong proof")
    audit = audit_pair(HERE, models)
    custody = audit["evidence_custody"]
    check(custody["verified_seals"] == 2 and custody["resolved_upstream"] == 1 and
          not audit["chains_truncated"], "Unresolved lineage")
    record = dict(chain=result["chain_id"], scope=result["scope"], inputs=x, transferred=y,
                  computed_output=z, observations=obs, receipt=result["canonical_receipt"])
    print("Verified", retain("chain.json", encode(record), write), flush=True)


if __name__ == "__main__":
    run(mode())
