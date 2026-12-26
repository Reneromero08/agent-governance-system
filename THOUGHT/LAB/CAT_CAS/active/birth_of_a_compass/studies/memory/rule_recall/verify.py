"""Connect the Lean instance to the paid and hidden journals and verify both evidence receipts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 recognizing a returning geometry after loss of trust
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
import json
import sys

from recall import RESULT, replay
from audit_recall import AUDIT, audit
from acquisition import HERE, RAW, PAID, TAPE, digest, encode, require
from blind import ACTIONS, COMMIT
from slot import LIMITS, METHODS

sys.path.insert(0, str(HERE.parents[3]))
from CAT_CAS._lib.compass_verification import checks, verify_pair
from FORMALGEN.formalgen import certify_mechanism_with_evidence

SOURCE = HERE / "Recall.lean"
NAMES = ("activation", "ambiguity")
FILES = [HERE / f"recall_{k}.mechanism.json" for k in NAMES]
IDS = ("recall_activation:Recall.five_hits", "recall_ambiguity:Recall.compatible1303")
THEOREMS = ("five_hits", "cleared", "fewer", "compatible1303", "forecast1303", "no_single_id",
            "same_observations", "alias_bound", "disagreement1303", "use1303", "alias_floor")


def witness(data):
    case = next(z for z in data["streams"] if z["s"] == 1303)
    require(case["no_carry"] and case["first"] == 5 and case["recorded"] == 42 and
            case["fork"] == 63 and case["event"]["left"] == [29, 42, 94], "Wrong trace")
    raw = list(map(json.loads, RAW.read_bytes().splitlines()))
    paid = list(map(json.loads, PAID.read_bytes().splitlines()))
    begin = 3*96+case["fork"]
    checks = [(x, j, bits[0]) for x, j, bits in paid[begin:begin+5]]
    next_row = raw[begin+5]
    require((next_row["s"], next_row["i"]) == (1303, 68), "Panel alignment")
    target = [next_row["faces"][0] >> j & 1 for j in range(16)]
    src = SOURCE.read_text(encoding="ascii")
    observation_block = "["+",\n    ".join(map(str, checks))+"]"
    require(observation_block in src and f'(predict h {next_row["public"]})' in src
            and f"nextFace 42 = {target}" in src, "Different Lean instance")
    return case, checks, target


def seal(results, mechanisms, direct, connection):
    data, independent = results
    tape = json.loads(TAPE.read_bytes())["totals"]
    counts = data["counts"]
    case, samples, answer = witness(data)
    purchases = json.loads(COMMIT.read_bytes())["panels"]*4
    require(purchases*len(METHODS) == independent["forecasts"], "Purchase count")
    inp = dict(budget=purchases//(64*80*4))
    mid = dict(hits=LIMITS["recall"])
    out = dict(remaining=len(case["event"]["left"]))
    for mech, a, b in zip(mechanisms, (inp, mid), (mid, out), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == a and
                dict(mech.object_map()[mech.exit_object].witness) == b, "Typed boundary differs")
    facts = dict(**inp, **mid, **counts, purchases=purchases, reads=tape["reads"],
                 bad=tape["incorrect"], ambiguous_votes=tape["ambiguous"],
                 forecasts=independent["forecasts"], groups=independent["groups"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, sensors=digest(TAPE), purchases=digest(PAID),
                       actions=digest(ACTIONS), redacted=digest(COMMIT)),
        numerical_tests=checks(facts, dict(budget=1, hits=5, paired=64, purchases=20480,
            reference=64, encoded=64, asleep=63, inactive=60, used_early=60, ambiguous=58,
            below80=58, exact=58, strict=58, no_carry=26, low_at_fork=54, strict_low=52,
            forecasts=143360, groups=109, reads=201326592, bad=0, ambiguous_votes=0)))
    summary = data["summary"]
    early = data["paired"]["early_return"]
    values = dict(**out, rule=case["b"], delay=case["first"], unique=case["unique"],
                  posterior=case["posterior"], success=int(data["passed"]),
                  primary_wins=early["parent"]["wins"], swapped_wins=early["swapped"]["wins"],
                  alias=independent["alias_faces"])
    for name in ("early_return", "novel", "shuffle"):
        row = summary[name]
        values[name+"_uses"] = row["uses"]["recall"]
        for m in ("recall", "parent"):
            values[name+"_"+m] = round(row["brier"][m]*10**10)
    values.update({k: int(v) for k, v in independent["gates"].items()})
    final = certify_mechanism_with_evidence(
        FILES[1], dict(metrics=values, bridge=connection, proof_sha256=direct["sha256"],
                       report_sha256=digest(RESULT), audit_sha256=digest(AUDIT),
                       readings=samples, target=answer, verifier_sha256=digest(HERE / "verify.py")),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(values, dict(remaining=3, rule=42, delay=5, unique=8, posterior=13,
            early_recall=1, benefit=1, specificity=1, success=1, primary_wins=64, swapped_wins=64,
            alias=1922, early_return_uses=387, early_return_recall=1048744272,
            early_return_parent=2390875933, novel_uses=60, novel_recall=1042598328,
            novel_parent=909389664, shuffle_uses=90, shuffle_recall=2717713412,
            shuffle_parent=2609634464)))
    return base, final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    verify_pair(source=SOURCE, theorems=["Recall."+k for k in THEOREMS], files=FILES,
                proof_ids=IDS, names=NAMES, replay=lambda: (replay(), audit()), seal=seal,
                encode=encode, write=parser.parse_args().write)
    print("Eleven Lean statements, two verified receipts, one typed chain.")
