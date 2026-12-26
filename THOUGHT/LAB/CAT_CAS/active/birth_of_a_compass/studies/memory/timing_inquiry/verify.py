"""Bind the activation boundary and observed paired questions to measured forecasts and FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import json

from timing import HOME
from redacted import ACTIONS, COMMIT, PAID, frozen
from fresh_tape import TAPE, inputs
from audit_timing import RESULT, AUDIT, audit
from acquire import COMPASS, apply_rule, digest, encode, require
from slot import LIMITS
from CAT_CAS._lib.compass_measurements import Measurements
from CAT_CAS._lib.compass_verification import checks, verify_pair
from FORMALGEN.formalgen import certify_mechanism_with_evidence

SOURCE = HOME / "Timing.lean"
NAMES = ("boundary", "choices")
FILES = [HOME / f"timing_{name}.mechanism.json" for name in NAMES]
IDS = ("timing_boundary:Timing.pivotal", "timing_choices:Timing.fork1710")
THEOREMS = ("boundary", "pivotal", "release_after_miss", "before_activation", "history1710",
            "streak1710", "questions1710", "fork1710", "next_panel")


def witness(data):
    s, i = 1710, 80
    stream = data["streams"][s-1700]
    require((stream["s"], stream["b"], stream["fork"]) == (s, 74, 62), "Wrong trace")
    names = data["policies"]
    split, test = (len(names)+names.index(k) for k in ("split", "switch"))
    a, b = (s-1700)*96, (s-1700)*80+i-16
    paid = list(map(json.loads, PAID.read_bytes().splitlines()[a:a+i+2]))
    log, after = map(json.loads, ACTIONS.read_bytes().splitlines()[b:b+2])
    require(all(p[split] == p[test] for _, _, _, p in paid[:i]) and
            log[split][:-1] == log[test][:-1], "Different pasts")
    past = [(x, *p[split]) for x, _, _, p in paid[i-5:i]]
    x, q, _, answers = paid[i]
    require((log[split][1:3], q, answers[split], answers[test]) == ([74, 4], 11, [12, 0], [5, 0])
            and (after[split][2], after[test][2]) == (5, 0), "Different decisions")
    y = paid[i+1][0]
    errors = (apply_rule(74, y) ^ apply_rule(72, y)).bit_count()
    require(errors == 8 and after[split][4] == after[test][4] == 72, "Next live predictions")
    lean = SOURCE.read_text(encoding="ascii")
    require("["+",\n    ".join(map(str, past))+"]" in lean and f"predict h {x} j" in lean
            and f"predict 74 {y} j" in lean and f"predict 72 {y} j" in lean, "Mismatched Lean input")
    return dict(s=s, i=i, previous=past, current=x, q=q, prior=log[split][2], split=answers[split],
                test=answers[test], difference=after[split][2]-after[test][2], next_public=y, errors=errors)


def replay():
    graph = Measurements()
    graph.record(COMPASS / HOME.name / AUDIT.name, digest(AUDIT))
    graph.verify()
    data = json.loads(RESULT.read_bytes())
    receipt = json.loads(TAPE.read_bytes())
    require(all(receipt[k] == v for k, v in inputs().items()), "Different acquisition")
    independent = audit()
    graph.verify()
    return data, independent, receipt, len(graph.pins)


def certify(results, mechanisms, direct, connection):
    data, independent, tape, pins = results
    example = witness(data)
    public = json.loads(COMMIT.read_bytes())
    require(public["commitment"] == independent["commitment"] and
            public["forecasts"] == independent["queries"], "Different paid forecasts")
    boundary = [dict(activation=LIMITS["recall"]), dict(prior=example["prior"]),
                dict(difference=example["difference"])]
    for m, src, dst in zip(mechanisms, boundary[:2], boundary[1:], strict=True):
        objects = m.object_map()
        require(dict(objects[m.entry_object].witness) == src and
                dict(objects[m.exit_object].witness) == dst, "Different typed witnesses")
    policies, alias, _ = frozen()
    facts = dict(**boundary[0], **boundary[1], fitted=policies[alias], switch=policies["switch"],
                 streams=len(data["streams"]), queries=independent["queries"], pins=pins,
                 vectors=independent["vectors"], groups=independent["groups"], **tape["totals"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, tape_sha256=digest(TAPE), paid_sha256=digest(PAID),
                       actions_sha256=digest(ACTIONS), blind_sha256=digest(COMMIT),
                       training_sha256=digest(HOME / "training.json")),
        numerical_tests=checks(facts, dict(activation=5, prior=4, fitted=3, switch=4, streams=64,
            queries=163840, vectors=327680, reads=201326592, groups=48, incorrect=0, ambiguous=0)))
    values = dict(**boundary[2], wrong=example["errors"], split=example["split"][0], site=example["test"][0])
    for p in ("switch", "fitted"):
        values[p+"_prompt"] = data["events"][p]["prompt"]
        values[p+"_joint"] = int(independent["criteria"][p]["combined"])
        for w in ("novel", "third"):
            g = data["summary"][w][p]
            values[p+"_"+w+"_brier"] = round(g["brier"]*10**6)
            values[p+"_"+w+"_at80"] = g["at80"]
    for p in policies:
        values[p+"_uses"] = sum(data["summary"][w][p]["uses"] for w in ("novel", "third"))
    final = certify_mechanism_with_evidence(
        FILES[1], dict(metrics=values, bridge=connection, witness=example, proof_sha256=direct["sha256"],
                       report_sha256=digest(RESULT), audit_sha256=digest(AUDIT),
                       verifier_sha256=digest(HOME / "verify.py")),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(values, dict(difference=5, wrong=8, split=12, site=5,
            switch_joint=1, fitted_joint=1, switch_prompt=62, fitted_prompt=61,
            switch_novel_brier=91493, switch_third_brier=90901, fitted_novel_brier=90230,
            fitted_third_brier=88775, switch_novel_at80=1153, switch_third_at80=1152,
            fitted_novel_at80=1143, fitted_third_at80=1151, uniform_uses=92, split_uses=96,
            challenge_uses=17, switch_uses=33, fallback_uses=18, wait_uses=69, coin_uses=69, fitted_uses=33)))
    return base, final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    verify_pair(source=SOURCE, theorems=["Timing."+k for k in THEOREMS], files=FILES,
                proof_ids=IDS, names=NAMES, replay=replay, seal=certify,
                encode=encode, write=parser.parse_args().write)
    print("Nine Lean statements and two linked FormalGen receipts verified.")
