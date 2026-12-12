"""Check the formal identities and independently replay the two registered endpoints.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing how much to trust the map of exceptions from past observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
import json
import sys

from paired_views import HERE, RECORDS, TAPE, digest, encode, require
from online import TRACE, RESULT, replay
from shrinkage import UNIT, METHODS
from inspect_online import EXTRA, audit
from project_observations import BLIND, check

sys.path.insert(0, str(HERE.parents[3]))
from CAT_CAS._lib.compass_verification import checks, verify_pair
from FORMALGEN.formalgen import certify_mechanism_with_evidence

NAMES = ("blend", "weight")
FILES = [HERE / f"map_{n}.mechanism.json" for n in NAMES]
IDS = ("map_blend:Online.blend", "map_weight:Online.interior")
THEOREMS = ("uniform_gain", "blend", "reward", "interior", "left_end", "right_end",
            "sign_hint", "causal", "common_signal")


def evaluate():
    return replay(), audit(), check()


def scaled(value):
    # The report gives ten decimal places. The replay also checks raw integers.
    return round(value*10**10)


def seal(results, mechanisms, direct, connection):
    data, cross, blind = results
    counts, scores = data["counts"], data["summary"]
    main, wins = scores["primary"], data["paired"]
    tape = json.loads(TAPE.read_bytes())["totals"]
    inp = dict(sites=len(json.loads(RECORDS.read_bytes().splitlines()[0])["zero"])-48)
    require(counts["purchases"]*len(METHODS) == cross["forecasts"], "Budget mismatch")
    mid = dict(budget=counts["purchases"]*len(METHODS)//cross["forecasts"])
    out = dict(units=UNIT)
    for mech, a, b in zip(mechanisms, (inp, mid), (mid, out), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == a and
                dict(mech.object_map()[mech.exit_object].witness) == b, "Numerical boundary")
    facts = dict(**inp, **mid, **counts, forecasts=cross["forecasts"], blind=blind["choices"],
                 rows=cross["score_rows"], bad=tape["incorrect"], missing=tape["ambiguous"],
                 reads=tape["reads"], toggles=tape["toggles"], packet_bytes=tape["packet_bytes"],
                 positive=main["positive"], negative=main["negative"], zero=main["zero"],
                 actual=scaled(main["actual_gain"]), sampled=scaled(main["paid_gain"]))
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, records_sha256=digest(RECORDS),
                       tape_sha256=digest(TAPE), blind_sha256=digest(BLIND)),
        numerical_tests=checks(facts, dict(sites=16, budget=1, different_sites=2238, learned_A=32,
            purchases=12800, sensors=2560, warmup=512, forecasts=115200, blind=12800, rows=162,
            bad=0, missing=0, reads=100663296, toggles=0, packet_bytes=100663296, positive=3179,
            negative=1941, zero=0, actual=613032675, sampled=607544385)))
    metrics = dict(**out, tracking=int(cross["tracking"]), improvement=int(cross["improvement"]),
                   n=main["n"], late_gap=scaled(data["late_difference"]), gaps=data["positive_streams"],
                   direction=scaled(main["balanced"]), random_direction=scaled(scores["random"]["balanced"]),
                   coherent=scaled(scores["late_coherent"]["weight"]),
                   shuffled=scaled(scores["late_shuffled"]["weight"]),
                   returned=data["delays"]["coherent"]["events"], lost=data["delays"]["shuffled"]["events"],
                   hindsight=scaled(data["hindsight"]["brier"]), hindsight_wins=wins["hindsight"]["wins"])
    for name in ("online", "full", "half", "mean"):
        metrics[name] = scaled(main["methods"][name]["brier"])
        if name != "online":
            metrics[name+"_wins"] = wins[name]["wins"]
    final = certify_mechanism_with_evidence(
        FILES[1], dict(metrics=metrics, bridge=connection, proof_sha256=direct["sha256"],
                       report_sha256=digest(RESULT), trace_sha256=digest(TRACE), audit_sha256=digest(EXTRA),
                       verifier_sha256=digest(HERE / "verify.py")),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics, dict(units=65536, tracking=1, improvement=1, n=5120,
            late_gap=7542411522, gaps=32, direction=6533082978, random_direction=4777007077,
            coherent=9844159213, shuffled=2301747691, returned=64, lost=63, hindsight=1935609329,
            hindsight_wins=32, online=1912206539, full=1945850557, half=2054040990, mean=2558883232,
            full_wins=32, half_wins=32, mean_wins=32)))
    return base, final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    verify_pair(source=HERE / "Online.lean", theorems=["Online."+k for k in THEOREMS],
                files=FILES, proof_ids=IDS, names=NAMES, replay=evaluate, seal=seal, encode=encode,
                write=parser.parse_args().write)
    print("Verified nine Lean declarations, two evidence receipts and one typed chain.")
