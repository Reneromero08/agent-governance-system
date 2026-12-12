"""Certify the finite memory identities and preserve the failed overall registration.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to retire evidence about exception locations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
import json
import sys

from fit import MODEL, SEARCH, fit
from forget import RESULT, replay
from panels import HERE, paths, require
from retention import METHODS, digest, encode
from public_run import RECEIPT
from audit_memory import AUDIT, audit
from carryover import FILE, diagnose

sys.path.insert(0, str(HERE.parents[3]))
from CAT_CAS._lib.compass_verification import checks, verify_pair
from FORMALGEN.formalgen import certify_mechanism_with_evidence

NAMES = ("reset", "rebuild")
FILES = [HERE / f"memory_{n}.mechanism.json" for n in NAMES]
IDS = ("memory_reset:Retention.reset", "memory_rebuild:Retention.rebuild")
THEOREMS = ("scale_step", "severe", "small_loss", "keep", "reset", "below_half",
            "zero_weight", "rebuild", "same_prefix", "decomposition")


def evaluate():
    return fit(), replay(), audit(), diagnose()


def seal(results, mechanisms, direct, connection):
    model, data, cross, extra = results
    total, scores = data["totals"], data["summary"]
    tapes = [json.loads(paths(k)[2].read_bytes())["totals"] for k in ("train", "test")]
    n = cross["faces"]
    purchased = sum(total[k]["n"] for k in ("primary", "rule", "shuffle", "coin"))
    require(cross["forecasts"] == purchased*len(METHODS) and n == purchased, "Purchase count")
    inp = dict(budget=purchased//n)
    mid = dict(bins=len(model["table"]))
    out = dict(units=model["unit"])
    for mech, a, b in zip(mechanisms, (inp, mid), (mid, out), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == a and
                dict(mech.object_map()[mech.exit_object].witness) == b, "Numerical boundary")
    facts = dict(**inp, **mid, labels=model["labels"], search=model["unique"],
                 constant=model["constant"], trained=cross["trained"], tested=cross["tested"],
                 forecasts=cross["forecasts"], matched=cross["prefixes"], rows=cross["score_rows"],
                 reads=sum(t["reads"] for t in tapes), bad=sum(t["incorrect"] for t in tapes),
                 ambiguous=sum(t["ambiguous"] for t in tapes),
                 reset=total["instant_to_shuffle"]["reset"], continued=total["unchanged_to_shuffle"]["reset"],
                 mature_rule=total["mature_rule"]["reset"], mature_shuffle=total["mature_shuffle"]["reset"])
    facts.update({f"level_{i}": v for i, v in enumerate(model["table"])})
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, model_sha256=digest(MODEL),
                       search_sha256=digest(SEARCH), training_sha256=digest(paths("train")[2]),
                       test_sha256=digest(paths("test")[2]), blind_sha256=digest(RECEIPT)),
        numerical_tests=checks(facts, dict(budget=1, bins=4, labels=10240, search=637, constant=13,
            trained=32, tested=32, forecasts=281600, matched=64, rows=726, reads=201326592, bad=0,
            ambiguous=0, reset=18, continued=0, mature_rule=0, mature_shuffle=80,
            level_0=0, level_1=12, level_2=16, level_3=16)))
    early = data["paired"]["first4"]
    values = dict(**out, passed=int(data["passed"]), early=total["first4"]["n"],
                  faces=total["primary"]["n"], wins=early["r12"]["wins"],
                  fixed=early["r13"]["wins"], delayed=early["delayed"]["wins"],
                  overall=data["paired"]["primary"]["r12"]["wins"],
                  diagnostic=extra["report"]["pooled"]["n"])
    values.update({k: int(v) for k, v in cross["gates"].items()})
    for group in ("first4", "primary", "mature_rule", "mature_shuffle"):
        for m in ("learned", "r12"):
            values[group+"_"+m] = round(scores[group]["brier"][m]*10**10)
    final = certify_mechanism_with_evidence(
        FILES[1], dict(metrics=values, bridge=connection, proof_sha256=direct["sha256"],
                       report_sha256=digest(RESULT), audit_sha256=digest(AUDIT),
                       exploratory_sha256=digest(FILE), verifier_sha256=digest(HERE / "verify.py")),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(values, dict(units=16, passed=0, recovery=0, stability=1, timing=1,
            early=512, faces=5120, wins=16, fixed=21, delayed=27, overall=22, diagnostic=384,
            first4_learned=2891759060, first4_r12=2907327548, primary_learned=1861316872,
            primary_r12=1867692456, mature_rule_learned=27451325, mature_rule_r12=36999999,
            mature_shuffle_learned=2607001855, mature_shuffle_r12=2630652234)))
    return base, final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    verify_pair(source=HERE / "Retention.lean", theorems=["Retention."+k for k in THEOREMS],
                files=FILES, proof_ids=IDS, names=NAMES, replay=evaluate, seal=seal, encode=encode,
                write=parser.parse_args().write)
    print("Ten Lean declarations, two receipts, one verified chain. Overall experiment failed.")
