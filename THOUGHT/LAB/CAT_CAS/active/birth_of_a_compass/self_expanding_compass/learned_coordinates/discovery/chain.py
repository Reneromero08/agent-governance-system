"""Verify two live, linked FormalGen measurements for the learned diagnostic.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
import json

from common import HOME, HERE, archive, check, filehash, ident, keep, mode, read
from admit import TRAINED, reopen
from cold import PIN
from evaluate import EVIDENCE, summary
from experiment import PROPOSALS, PACKETS
from transfer import ADMITTED
from formalgen import FormalGenPipeline, NumericalTestSpec, certify_mechanism_with_evidence
from formalgen.loader import mechanism_from_json
from formalgen.paired import audit_pair, check_pair

SCORES = "ea18045c173abad431a5b04f3db719a7be19ca55012efb8a0f0a0aa000f980e1"
RETURN = "39717250144f7009c02a5ab371d69a899e7b77f30a24a9c9d790ae9ad6ba7bef"
IDS = ("compass_discovery", "compass_requery")
FILES = [HOME/(k+".mechanism.json") for k in IDS]


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def artifacts(*names):
    paths = [(HOME/name).resolve() for name in names]
    return {str(p.relative_to(HERE.parent)): filehash(p) for p in paths}


def measurements():
    archive()
    training = read("discovery.json", TRAINED)
    approval = read("admission.json", ADMITTED)
    pattern = reopen((HOME/"aperture.holo").read_bytes(), PIN)
    check(pattern == approval["program"] == training["best"]["program"], "Unbound discovery")
    replay = read("revisit.json", RETURN)
    check([dict(x, predictions=[True, False]) for x in training["conflicts"]] == replay["resolved"],
          "Missing repair")
    proposals = read("proposals.json", PROPOSALS)
    check(proposals["restart"]["warm"] == proposals["restart"]["cold"], "Restart changed")
    receipt = read("certificates.json", EVIDENCE)
    scores = read("scores.json", SCORES)
    measured = summary(proposals, scores["limits"], scores["outcomes"], receipt)
    check(all(ident(scores[k]) == ident(v) for k, v in measured.items()), "Comparison changed")
    core = measured["groups"]["core"]
    x = dict(conflicts=len(training["conflicts"]), seeds=len(training["runs"]), panels=len(core["ids"]))
    y = dict(resolved=len(replay["resolved"]), improved=approval["improved"], aperture_mask=pattern,
             reloaded=core["completed"], minimal=core["expected"], recovered=core["recovered"],
             panel_ceiling=core["bounded"])
    def split(arm):
        return sum(core["arms"][arm]["split"])
    z = dict(measured=split("learned"), previous=split("old"), random_views=split("random"),
             one_level=split("once"), exact_solver=split("algebra"), increase=core["vs"]["old"]["gap"],
             recursion_gain=measured["groups"]["higher"]["vs"]["once"]["gap"],
             false_splits=measured["controls"]["false_splits"],
             sealed_installs=measured["controls"]["sealed_installs"])
    first = artifacts(*training["hashes"], *approval["hashes"], *proposals["hashes"],
                      "proposals.json", "revisit.json", "revisit.py", "RESTART.md")
    last = artifacts(*receipt["hashes"], *scores["hashes"], *PACKETS.values(), "scores.json",
                     "chain.py", "proposals.json", "aperture.holo")
    return (x, y, z), (first, last)


def issue(write):
    states, evidence = measurements()
    models = [mechanism_from_json(path) for path in FILES]
    seals = []
    for i, (path, model) in enumerate(zip(FILES, models, strict=True)):
        a, b = states[i:i+2]
        entry, output = (model.object_map()[k] for k in (model.entry_object, model.exit_object))
        check(dict(entry.witness) == a and dict(output.witness) == b, "Measurement drift")
        tests = [NumericalTestSpec(k, "Replay "+k, lambda k=k: b[k], v, rel_tol=0)
                 for k, v in output.witness]
        seals.append(certify_mechanism_with_evidence(
            path, dict(inputs=a, metrics=b, compass_files_sha256=evidence[i]), numerical_tests=tests,
            upstream_receipt_hash=seals[0]["receipt"]["receipt_hash"] if i else None))
    check_pair(FILES, models, seals)
    for mid, seal in zip(IDS, seals, strict=True):
        key = keep("evidence_"+mid+".json", encode(seal), write)
        print(mid, key, seal["formalgen_certification"]["record_sha256"], flush=True)
    return states, models


def run(write):
    states, models = issue(write)
    pipe = FormalGenPipeline()
    for model in models:
        rec = pipe.register_mechanism(model)
        check(rec.accepted and rec.lean_certification["point_status"] == "lean_kernel_verified",
              "Missing point proof")
    chain = pipe.certify_chain(list(IDS))
    check(chain["certified"] and chain["equation_witness_verified"] and
          chain["scope"] == "equation_witness" and not chain["opaque_steps"] and
          not chain["unresolved_conditions"] and not chain.get("model_conflicts") and
          chain["lean"]["status"] == chain["point"]["status"] == "lean_kernel_verified" and
          not chain["receipt_errors"], "Unbound comparison "+str(chain["reason"]))
    proof = chain["chain_proof"]
    x, y, z = ({k: str(v) for k, v in point.items()} for point in states)
    check(proof["exact_states"] == [x, y, y, z] and chain["computed_output"] == z and
          proof["bindings"] == [tuple((k, k) for k in y)] and not proof["interface_steps"] and
          proof["exact_transfers"] == [{"d:"+k: v for k, v in y.items()}], "Different transfer")
    obs = proof["observations"]
    check([o["theorem"] for o in obs] == ["Aperture.exact_family", "Aperture.feasible"] and
          [o["evidence_sha256"] for o in obs] ==
          [filehash(HOME/("evidence_"+mid+".json")) for mid in IDS], "Unbound measurements")
    audit = audit_pair(HOME, models)
    custody = audit["evidence_custody"]
    check(custody["verified_seals"] == 2 and custody["resolved_upstream"] == 1 and
          not audit["chains_truncated"], "Unverified custody")
    record = dict(chain=chain["chain_id"], scope=chain["scope"], inputs=x, transferred=y,
                  computed_output=z, observations=obs, receipt=chain["canonical_receipt"])
    print("Certified handoff", keep("chain.json", encode(record), write), flush=True)


if __name__ == "__main__":
    run(mode())
