"""Bind a live Lean check, a measured counterexample and two FormalGen receipts to the replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a paid comparison to challenge a remembered translation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import json

from acquire import HERE, RAW, TAPE, apply_rule, digest, encode, require
from audit_challenge import AUDIT, audit
from challenge import RESULT, replay
from questions import ACTIONS, COMMIT, PAID, WINDOW

from CAT_CAS._lib.compass_verification import checks, verify_pair
from FORMALGEN.formalgen import certify_mechanism_with_evidence

SOURCE = HERE / "Challenge.lean"
NAMES = ("separation", "counterexample")
FILES = [HERE / f"challenge_{name}.mechanism.json" for name in NAMES]
IDS = ("challenge_separation:Challenge.separate", "challenge_counterexample:Challenge.disproof1503")
THEOREMS = ("optimum", "separate", "compatible", "before", "measured", "disproof1503")


def witness(data):
    s, i, k = 1503, 91, 4
    case = data["streams"][s-1500]
    require((case["s"], case["b"], case["fork"]) == (s, 2, 62), "Changed trace schedule")
    t, u = (s-1500)*96+i, (s-1500)*80+i-16
    raw = json.loads(RAW.read_bytes().splitlines()[t])
    paid = PAID.read_bytes().splitlines()
    log = ACTIONS.read_bytes().splitlines()
    state, after = (json.loads(log[v])[k] for v in (u, u+1))
    h, q, j = state[1], state[-1], state[9]
    require((raw["s"], raw["i"], h, q, j, state[2], after[2]) == (s, i, 2, 3, 8, 4, 5),
            "Different confirmation")
    previous = [(x, *pairs[k]) for x, _, pairs in map(json.loads, paid[t-WINDOW:t])]
    left = [r for r in range(96) if all((apply_rule(r, x) >> v & 1) == y for x, v, y in previous)]
    x = raw["public"]
    mask = apply_rule(h ^ 2, x) ^ apply_rule(h, x)
    require(left == [0, 9, 85] and state[8] == len(left) and mask >> j & 1 and not mask >> q & 1,
            "Different recent alternatives or answers")
    text = SOURCE.read_text(encoding="ascii")
    require("["+",\n    ".join(map(str, previous))+"]" in text
            and f"predict h {x} j" in text and f"candidates = {left}" in text
            and f"selected = {j}" in text and f"conflict {q} 0" in text, "Different Lean trace")
    return dict(s=s, i=i, observations=previous, public=x, stored=h, true_rule=h ^ 2,
                left=left, sampled=q, proposed=j, actual_run=after[2])


def certify(results, mechanisms, direct, connection):
    data, independent = results
    example = witness(data)
    tape = json.loads(TAPE.read_bytes())
    public = json.loads(COMMIT.read_bytes())
    require(public["commitment"] == independent["commitment"], "Different blind replay")
    boundary = [dict(budget=independent["query_decisions"]//(64*80*16)),
                dict(sites=16), dict(rivals=len(example["left"]))]
    for m, a, b in zip(mechanisms, boundary[:2], boundary[1:], strict=True):
        objects = m.object_map()
        require(dict(objects[m.entry_object].witness) == a and dict(objects[m.exit_object].witness) == b,
                "Different typed witnesses")

    facts = dict(**boundary[0], **boundary[1], window=WINDOW, **tape["totals"],
                 queries=independent["query_decisions"], vectors=independent["probability_vectors"],
                 groups=independent["groups"], streams=independent["streams"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, tape_sha256=digest(TAPE), paid_sha256=digest(PAID),
                       actions_sha256=digest(ACTIONS), blind_sha256=digest(COMMIT)),
        numerical_tests=checks(facts, dict(budget=1, sites=16, window=5, queries=81920, vectors=163840,
            streams=64, reads=201326592, groups=52, incorrect=0, ambiguous=0, toggles=0)))
    values = dict(**boundary[2], site=example["proposed"], streak=example["actual_run"],
                  **data["separation"], **{k: int(v) for k, v in independent["criteria"].items()})
    for p in ("uniform", "challenge"):
        values[p+"_prompt"] = data["returns"][p]["prompt"]
        for arm in ("novel", "third", "shuffle"):
            row = data["summary"][arm][p]
            values[p+"_"+arm] = row["uses"]
            values[p+"_"+arm+"_error"] = round(row["brier"]*10**6)
    final = certify_mechanism_with_evidence(
        FILES[1], dict(metrics=values, bridge=connection, witness=example, proof_sha256=direct["sha256"],
                       report_sha256=digest(RESULT), audit_sha256=digest(AUDIT),
                       verifier_sha256=digest(HERE / "verify.py")),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(values, dict(rivals=3, site=8, streak=5, eligible=61, possible=28,
            uniform=6, challenge=26, prevent=1, preserve=1, costs=1, uniform_prompt=61, challenge_prompt=63,
            uniform_novel=43, challenge_novel=3, uniform_third=55, challenge_third=8,
            uniform_shuffle=84, challenge_shuffle=75, uniform_novel_error=96182,
            challenge_novel_error=98040, uniform_third_error=97743, challenge_third_error=104949,
            uniform_shuffle_error=271905, challenge_shuffle_error=266897)))
    return base, final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    verify_pair(source=SOURCE, theorems=["Challenge."+k for k in THEOREMS], files=FILES,
                proof_ids=IDS, names=NAMES, replay=lambda: (replay(), audit()), seal=certify,
                encode=encode, write=parser.parse_args().write)
    print("Six Lean statements, two linked receipts and one verified chain.")
