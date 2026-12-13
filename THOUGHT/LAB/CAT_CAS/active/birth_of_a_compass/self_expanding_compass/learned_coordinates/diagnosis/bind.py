"""Check the sealed outcomes and the exact FormalGen handoff for this finite cohort.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict which coordinate changes help the reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite binary response panels, software only
"""
import json

from shared import HOME, HERE, archive, check, filehash, mode, read, retain
from analysis_rules import analyze, arm
from commission import BANKS, PROPOSALS
from formalgen import FormalGenPipeline, NumericalTestSpec, certify_mechanism_with_evidence
from formalgen.loader import mechanism_from_json
from formalgen.paired import audit_pair, check_pair
from ledger import WIDTH, ident
from panels import prepare, public
from proof import SCORES, certify
from propose import FORECAST, validate
from score import CERTIFICATES

PROOF = "69ac568bf6736c759393fd858448eaf7005717858a6b20be4f5231e9b0e03cab"
IDS = ("compass_omission", "compass_width")
FILES = [HOME/(name+".mechanism.json") for name in IDS]


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def bound_files(names):
    paths = [(HOME/name).resolve() for name in names]
    return {str(p.relative_to(HERE.parent)): filehash(p) for p in paths}


def measurements():
    archive()
    proof = read("proof.json", PROOF)
    check(proof["kernel"] == certify((HOME/"Omission.lean").read_text()), "Different proof")
    forecasts = read("forecasts.json", FORECAST)
    plans = read("proposals.json", PROPOSALS)["plans"]
    receipt = read("certificates.json", CERTIFICATES)
    report = read("scores.json", SCORES)
    cases, _, initial = prepare()
    check(cases == forecasts["cases"] == report["cases"] and WIDTH == 8, "Different cohort")
    validate(forecasts, public(cases, initial), plans)
    rows, limits, outcomes = forecasts["rows"], report["limits"], report["outcomes"]
    again = analyze(cases, rows, plans, outcomes, receipt, limits)
    check(all(ident(report[k]) == ident(v) for k, v in again.items()), "Changed comparison")
    short, edge = (again["tests"][k] for k in ("short", "edge"))
    first = [i for i, j in short["pairs"]]
    long, graph = (again["groups"][k]["ids"] for k in ("long", "open"))
    check(all(limits[i]["stable"] == 1 and
              rows[i]["x"]["removable"] == limits[i]["shortest"] for i in first+long),
          "Missing unique relation")

    def calls(ids, key):
        return sum(rows[i]["decisions"][key] for i in ids)

    def splits(ids, key):
        return sum(outcomes[arm(rows[i], key)][i]["full"] for i in ids)

    x = dict(short_pairs=len(first), edge_pairs=len(edge["pairs"]),
             long_panels=len(long), open_presentations=len(graph))
    y = dict(short_correct=short["directional"]["probe"], edge_correct=edge["directional"]["probe"],
             blocked_skips=len(long)-calls(long, "probe"),
             short_ceiling=sum(limits[i]["bounded"] for i in first),
             blocked_ceiling=sum(limits[i]["bounded"] for i in long),
             short_rank=sum(plans[i]["learned"]["combined"] for i in first), graph_count=len(graph))
    learned = splits(first, "probe")
    fixed = splits(first, "never")
    z = dict(short_learned=learned, short_fixed=fixed, short_sham=splits(first, "sham"),
             short_gain=learned-fixed, short_missed=y["short_ceiling"]-learned,
             long_learned=splits(long, "probe"), open_learned=splits(graph, "probe"),
             open_alarm=splits(graph, "alarm"), probe_calls=calls(graph, "probe"),
             alarm_calls=calls(graph, "alarm"),
             false_splits=sum(r["false_splits"] for group in outcomes.values() for r in group))
    upstream = ("diagnostic.py", "practice.json", "diagnosis.holo", "panels.py", "predict.py",
                "forecasts.json", "propose.py", "proposals.json", "PROTOCOL.md", "shared.py",
                "../decorrelated.holo", "../independence.holo", "../Coordinate.lean",
                "../../student.holo", "../SHA256SUMS", "../../SHA256SUMS", "Omission.lean")
    downstream = ("commission.py", "certificates.json", *BANKS.values(), "analysis_rules.py",
                  "measure.py", "score.py", "scores.json", "proof.py", "proof.json",
                  "../../Pulses.lean", "../../verifier.py", "../../evaluation.py", "bind.py")
    return (x, y, z), (bound_files(upstream), bound_files(downstream))


def issue(write):
    states, inputs = measurements()
    models = [mechanism_from_json(path) for path in FILES]
    records = []
    for i, (path, model) in enumerate(zip(FILES, models, strict=True)):
        entry, output = (model.object_map()[k] for k in (model.entry_object, model.exit_object))
        before, after = states[i:i+2]
        check(dict(entry.witness) == before and dict(output.witness) == after, "Different point")
        tests = [NumericalTestSpec(k, "Measured "+k, lambda k=k: after[k], v, rel_tol=0)
                 for k, v in output.witness]
        payload = dict(inputs=before, metrics=after, compass_files_sha256=inputs[i])
        record = certify_mechanism_with_evidence(
            path, payload, numerical_tests=tests,
            upstream_receipt_hash=records[0]["receipt"]["receipt_hash"] if i else None)
        records.append(record)
    check_pair(FILES, models, records)
    for mid, record in zip(IDS, records, strict=True):
        key = retain("evidence_"+mid+".json", encode(record), write)
        print(mid, key, record["formalgen_certification"]["record_sha256"], flush=True)
    return states, models


def run(write):
    states, models = issue(write)
    pipe = FormalGenPipeline()
    for model in models:
        rec = pipe.register_mechanism(model)
        check(rec.accepted and rec.lean_certification["point_status"] == "lean_kernel_verified",
              "Missing observation proof")
    result = pipe.certify_chain(list(IDS))
    check(result["certified"] and result["equation_witness_verified"] and
          result["scope"] == "equation_witness" and not result["opaque_steps"] and
          not result["unresolved_conditions"] and not result.get("model_conflicts") and
          result["lean"]["status"] == result["point"]["status"] == "lean_kernel_verified" and
          not result["receipt_errors"], "Failed chain "+str(result["reason"]))
    x, y, z = ({k: str(v) for k, v in point.items()} for point in states)
    proof = result["chain_proof"]
    check(proof["exact_states"] == [x, y, y, z] and result["computed_output"] == z and
          proof["bindings"] == [tuple((k, k) for k in y)] and not proof["interface_steps"] and
          proof["exact_transfers"] == [{"d:"+k: v for k, v in y.items()}], "Incomplete handoff")
    obs = proof["observations"]
    check([o["theorem"] for o in obs] == ["Diagnosis.omission", "Diagnosis.width"] and
          [o["evidence_sha256"] for o in obs] ==
          [filehash(HOME/("evidence_"+mid+".json")) for mid in IDS], "Unbound observation")
    audit = audit_pair(HOME, models)
    custody = audit["evidence_custody"]
    check(custody["verified_seals"] == 2 and custody["resolved_upstream"] == 1 and
          not audit["chains_truncated"], "Unverified custody")
    record = dict(chain=result["chain_id"], scope=result["scope"], inputs=x, transferred=y,
                  computed_output=z, observations=obs, receipt=result["canonical_receipt"])
    print("Exact transfer", retain("chain.json", encode(record), write), flush=True)


if __name__ == "__main__":
    run(mode())
