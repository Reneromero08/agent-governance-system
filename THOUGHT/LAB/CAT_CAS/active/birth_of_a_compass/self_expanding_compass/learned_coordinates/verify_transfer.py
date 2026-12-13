"""Verify the three EIGEN_BUDDY edit and transfer pairs without rewriting evidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B verify_transfer.py --replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer a verified instrument across coordinate changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed mixed-panel cohorts with simulated reversible measurements
"""
import argparse
import json

from labio import ROOT, HERE, check, keep, pin, verified
from ledger import filehash, ident, span
from geometry import import_memory
from formalgen import (FormalGenPipeline, NumericalTestSpec, audit_theory_directory,
                       certify_mechanism_with_evidence)
from formalgen.loader import mechanism_from_json
from formalgen.paired import check_pair
import follow
import recheck_formalgen as replay
import switch
import trial


STUDIES = {"absolute": "study", "relative": "follow", "switch": "switch"}
COMPASS = HERE.parent


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def choices(study):
    """Run the original blind worker again with the archived EIGEN_BUDDY weights."""
    prefix, _, schedule, apparatus, _ = replay.STUDIES[study]
    cases = schedule()
    episodes = [dict(survey=apparatus(c).survey(), trials=[]) for c in cases]
    streams = [c["stream"] for c in cases]
    proof = trial.certificate()
    if study == "switch":
        data = switch.prepare(episodes, streams, True)
        record = dict(**data, cases=cases, hashes=pin(*switch.INPUTS), proof=proof)
    else:
        data = (trial.prepare if study == "study" else follow.proposals)(episodes, streams)
        deps = trial.SOURCES if study == "study" else follow.DEPS
        record = dict(**data, cases=cases, hashes=pin(*deps), change_proof=proof)
    keep(prefix + "proposals.json", record, False)
    return record, episodes


def cohort(study, proposal, certificates, scores, episodes):
    """Count the public ties and check the proposed edits against the stored bank."""
    group = scores["groups"]["mixed"]["open"]
    learned = group["arms"]["learned"]
    baseline = "never" if study == "switch" else "fixed"
    fixed = group["arms"][baseline]
    cases = proposal["cases"]
    order = sorted((c["seed"], i) for i, c in enumerate(cases)
                   if c["kind"] == "mixed" and not c["sealed"])
    check(len(order) == 36 and [k for k, _ in order] == group["seeds"] and
          len(set(group["seeds"])) == 36, "Wrong mixed panels")
    check(len(cases) == len(episodes) == len(proposal["plans"]), "Misaligned study")
    proof = certificates["proof"]
    check(all(b["status"] == "lean_kernel_verified" for b in proof["batches"]),
          "Missing original Lean report")
    panels = []
    for (seed, i), actual, control in zip(order, learned["split"], fixed["split"], strict=True):
        plan = proposal["plans"][i]["learned"]
        ep = episodes[i]
        survey = ep["survey"]
        d = replay.STUDIES[study][3](cases[i])
        check(d.survey() == survey, "Changed calibration")
        frame = trial.transform(survey, plan["trace"])
        check(ident(frame["response"]) == plan["frame"], "Changed edit trace")
        # Four held-out preparations, paired with distinct states sharing the public token.
        ties = [x ^ y for x in range(16) if x not in d.pilots
                for y in range(16) if x != y and d.token(x) == d.token(y)]
        masks = []
        for j, event in enumerate(ep["trials"]):
            key = event["proof"]
            if not key:
                continue
            item = proof["learned"][key]
            check(ident(item) == key and item["prefix"] == ident(dict(survey=survey, trials=ep["trials"][:j])),
                  "Broken instrument binding")
            check(event["word"] in plan["queue"], "Unproposed instrument")
            signal = noise = 0
            for button in event["word"]:
                a, b = d.wires[button]
                signal ^= a
                noise ^= b
            check(noise == 0, "Unstable installed instrument")
            masks.append(signal)
        separated = sum(any((delta & m).bit_count() % 2 for m in masks) for delta in ties)
        check(actual == separated and len(ties) == 28, "Wrong separation count")
        capacity = len(survey["response"]) - span(survey["response"])
        check(plan["initial"] <= plan["combined"] <= capacity, "Impossible draft ranks")
        panels.append(dict(seed=seed, ties=len(ties), capacity=capacity, initial=plan["initial"],
                           combined=plan["combined"], edits=len(plan["trace"]), installed=len(masks),
                           learned=actual, fixed=control))

    def total(k):
        return sum(row[k] for row in panels)

    entry = dict(mixed_panels=len(panels), first_rank=total("initial"), capacity=total("capacity"))
    edit = dict(tied_pairs=total("ties"), rank_deficit=total("capacity") - total("initial"),
                edited_panels=sum(row["edits"] > 0 for row in panels),
                edit_count=total("edits"), combined_rank=total("combined"))
    score = learned["outcome"]
    check(score["possible"] == fixed["outcome"]["possible"] and score["queries"] == total("ties")
          and score["installed"] == total("installed") and score["split"] == total("learned")
          and fixed["outcome"]["split"] == total("fixed"), "Unequal score accounting")
    result = dict(installed=total("installed"), available=score["possible"], fixed=total("fixed"),
                  learned=total("learned"), gain=total("learned") - total("fixed"),
                  missed=score["possible"] - total("learned"), false_splits=score["false_splits"])
    check(result["gain"] == group["versus"][baseline]["gap"], "Inconsistent comparison")
    return entry, edit, result, panels


def measurements(tag, files):
    study = STUDIES[tag]
    prefix, bank, schedule, _, _ = replay.STUDIES[study]
    plans, certs, scores = (prefix + k + ".json" for k in ("proposals", "certificates", "scores"))
    p, c, s = (verified(f, files[f]) for f in (plans, certs, scores))
    change = p["proof" if study == "switch" else "change_proof"]
    check(change == trial.certificate() and p["cases"] == schedule(), "Changed experiment")
    check(c["hashes"] == pin(plans, bank) and c["histories"][-1]["learned"] == files[bank]
          and s["hashes"] == pin(certs), "Broken archive links")
    bank_data = import_memory((ROOT / bank).read_bytes(), files[bank])
    entry, edit, result, panels = cohort(study, p, c, s, bank_data)
    # Use only paths below the Compass. The trusted seal fixes the names and digests.
    artifacts = {ROOT / plans}
    artifacts.update((ROOT / f).resolve() for f in p["hashes"])
    artifacts.update(HERE / f for f in ("Pulses.lean", "student.holo", "verifier.py", "loop.py",
                                         "geometry.py", "panel.py", "evaluation.py", "ledger.py"))
    hashes = {str(f.relative_to(COMPASS)): filehash(f) for f in artifacts}
    first = dict(study=tag, cohort="mixed/open", coordinate_proof=change, compass_files_sha256=hashes)
    links = {str((ROOT / f).relative_to(COMPASS)): files[f] for f in (bank, certs, scores)}
    second = dict(first, compass_files_sha256={**hashes, **links}, panel_rows_sha256=ident(panels))
    return (entry, edit, result), (first, second)


def pair(tag, files):
    states, common = measurements(tag, files)
    paths = [ROOT / f"eigen_{tag}_{phase}.mechanism.json" for phase in ("edit", "transfer")]
    records = [mechanism_from_json(f) for f in paths]
    seals = []
    for i, (path, record) in enumerate(zip(paths, records, strict=True)):
        src, dst = (record.object_map()[k] for k in (record.entry_object, record.exit_object))
        check(dict(src.witness) == states[i] and dict(dst.witness) == states[i+1],
              "Measurement differs from the fixed point")
        metrics = states[i+1]
        tests = [NumericalTestSpec(k, "Mixed cohort " + k, lambda k=k: metrics[k], value, rel_tol=0)
                 for k, value in dst.witness]
        seals.append(certify_mechanism_with_evidence(
            path, dict(**common[i], inputs=states[i], metrics=metrics),
            numerical_tests=tests, upstream_receipt_hash=seals[0]["receipt"]["receipt_hash"] if i else None))
    check_pair(paths, records, seals)
    return records, seals, states


def certify(records, seals, states):
    """Require the live v2 witness and every transferred field, including explicit guards."""
    pipe = FormalGenPipeline()
    for record, seal in zip(records, seals, strict=True):
        keep("evidence_" + record.mechanism_id + ".json", encode(seal), False)
        rec = pipe.register_mechanism(record)
        check(rec.accepted and rec.lean_certification["point_status"] == "lean_kernel_verified",
              "Missing proof for " + record.mechanism_id)
    chain = pipe.certify_chain([m.mechanism_id for m in records])
    check(chain["certified"] and chain["equation_witness_verified"] and
          chain["scope"] == "equation_witness" and not chain["opaque_steps"] and
          not chain["unresolved_conditions"] and not chain.get("model_conflicts") and
          chain["lean"]["status"] == chain["point"]["status"] == "lean_kernel_verified" and
          not chain["receipt_errors"], "Chain failed: " + str(chain["reason"]))
    proof = chain["chain_proof"]
    x, y, z = ({k: str(v) for k, v in state.items()} for state in states)
    # Both ends of the handoff must carry the same five measured fields.
    check(proof["exact_states"] == [x, y, y, z] and chain["computed_output"] == z
          and proof["bindings"] == [tuple((k, k) for k in y)]
          and proof["exact_transfers"] == [{"d:" + k: v for k, v in y.items()}]
          and not proof["interface_steps"], "Inexact or incomplete transfer")
    observations = proof["observations"]
    check([o["theorem"] for o in observations] == ["Edit.undo", "Edit.preserves"] and
          [o["evidence_sha256"] for o in observations] ==
          [filehash(ROOT / ("evidence_" + r.mechanism_id + ".json")) for r in records],
          "Unbound edit proof")
    return dict(chain=chain["chain_id"], scope=chain["scope"], inputs=x, transferred=y,
                computed_output=z, observations=observations, receipt=chain["canonical_receipt"])


def verify(full=False):
    files = replay.archive()
    records, results = [], {}
    for tag, study in STUDIES.items():
        if full:
            choices(study)
            replay.run(study)
        models, seals, states = pair(tag, files)
        results[tag] = certify(models, seals, states)
        print(tag, results[tag]["computed_output"], flush=True)
        records.extend(models)
    audit = audit_theory_directory(ROOT, records)
    custody = audit["evidence_custody"]
    check(audit["strict_passed"] and not audit["chains_truncated"] and
          audit["screened_chain_count"] == 3 and custody["verified_seals"] == 6 and
          custody["resolved_upstream"] == 3, "Strict audit failure: " + str(audit["strict_failures"]))
    replay.archive()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true",
                        help="Also regenerate blind decisions and replay all study arms.")
    results = verify(parser.parse_args().replay)
    print("Verified chain receipts", keep("transfer_chains.json", encode(results), False))
