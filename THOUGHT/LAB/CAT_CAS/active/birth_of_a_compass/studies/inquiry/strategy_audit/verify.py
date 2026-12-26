"""Check the finite proofs and certify the preregistered negative result.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to audit a preferred question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter, defaultdict
import json
import sys

from arena import HERE, digest, encode, require
from train import FIT, LOG, frozen
from policy import UNIT, fit
from strategy import RECORDS, RESULT
from audit import EXTRA, audit

sys.path.insert(0, str(HERE.parents[3]))
from CAT_CAS._lib.compass_verification import KERNEL, checks, verify_pair
from FORMALGEN.formalgen import certify_mechanism_with_evidence

NAMES = ("gain", "exposure")
FILES = [HERE / f"strategy_{s}.mechanism.json" for s in NAMES]
THEOREMS = ("single_site", "uniform_gain", "gain_mean", "threshold", "audit_count", "known_blind",
            "weak_swap", "probe_total")
IDS = ("strategy_gain:Strategy.uniform_gain", "strategy_exposure:Strategy.audit_count")


def stability():
    # Diagnostic after freezing the fit. Does any single stream decide the winner?
    blocks = defaultdict(list)
    for row in map(json.loads, LOG.read_bytes().splitlines()):
        if row["i"] < 16:
            continue
        _, _, level, action, gain = row["bought"]
        block = blocks[row["s"]]
        if gain is not None:
            block[-1][-1] = gain
        block.append([level, action, None])
    winners = Counter()
    for omitted in blocks:
        model = fit([z for s, block in blocks.items() if omitted != s for z in block])
        rule = model["chosen"]
        winners[rule["cut"], rule["low"], rule["high"]] += 1
    return winners[0, 1, 1]


def replay():
    # Replay all decisions, worlds and measurements given the sealed tape votes.
    # The separate physical regenerators are train.py and strategy.py --check.
    audit_data = audit()
    return json.loads(RESULT.read_bytes()), audit_data


def seal(pair, mechanisms, direct, connection):
    data, extra = pair
    train = json.loads(FIT.read_bytes())
    model = frozen()
    first = json.loads(LOG.read_bytes().splitlines()[0])
    inp = dict(sites=len(first["zero"])-48)
    mid = dict(budget=len(first["bought"])//2)
    out = dict(unit=UNIT)
    for mech, x, y in zip(mechanisms, (inp, mid), (mid, out), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    cells = model["bins"]["0"][1]
    facts = dict(**inp, **mid, training=extra["training"], decisions=model["decisions"],
                 scored=model["scored"], target_samples=cells[0][0], audit_samples=cells[1][0],
                 target_gain=cells[0][1], audit_gain=cells[1][1], candidates=len(model["candidates"]),
                 learned_cut=model["chosen"]["cut"], route_rate=model["rate"], stable=stability(),
                 tape_reads=train["restoration"]["reads"], bad=train["restoration"]["incorrect"],
                 unclear=train["restoration"]["ambiguous"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, journal_sha256=digest(LOG), fit_sha256=digest(FIT)),
        numerical_tests=checks(facts, dict(sites=16, budget=1, training=6144, decisions=5120,
            scored=2513, target_samples=1262, audit_samples=1251, target_gain=2502183359,
            audit_gain=8963074484, candidates=12, learned_cut=0, route_rate=65536, stable=64,
            tape_reads=201326592, bad=0, unclear=0)))

    sc, t = data["scores"], data["timing"]
    picked = sc["primary"]["learned"]
    require(data["best_fixed"] == "p50" and picked == sc["primary"]["uniform"] ==
            sc["primary"]["constant"] == sc["primary"]["rate"] and
            sc["primary"]["reverse"] == sc["primary"]["target"], "Policy aliases")
    metrics = dict(**out, warmup=extra["warmup"], streams=len(data["streams"]), rows=extra["rows"],
                   comparisons=extra["purchases"], success=int(data["passed"]),
                   test_reads=data["restoration"]["reads"], positions=16*picked["devices"],
                   correct=picked["correct"], wrong=picked["confident_wrong"], held=picked["abstain"],
                   target_wrong=sc["primary"]["target"]["confident_wrong"],
                   beats_target=data["paired"]["target"]["wins"], beats_mix=data["paired"]["p50"]["wins"],
                   matched_hits=sc["matched"]["learned"]["hits"],
                   missed=sc["matched"]["target"]["confident_wrong"],
                   random_wrong=sc["matched"]["learned"]["confident_wrong"],
                   targeted_hits=sc["matched"]["p50"]["targeted_hits"],
                   exposure=t["learned"]["matched_first"]["observed"],
                   abandoned=t["learned"]["matched_drop"]["observed"],
                   false_drops=t["learned"]["false_drop"]["observed"],
                   weak_hits=sc["weak"]["learned"]["hits"], weak_drop=t["learned"]["weak_drop"]["observed"],
                   weak_right=sc["weak"]["learned"]["correct"], weak_old=sc["weak"]["target"]["correct"],
                   brier=round(picked["brier"]*10**9), mixed=round(sc["primary"]["p50"]["brier"]*10**9))
    expected = dict(unit=65536, warmup=384, streams=24, rows=77, comparisons=105600,
                    success=0, test_reads=75497472, positions=122880, correct=97539, wrong=1886,
                    held=49736, target_wrong=12737, beats_target=24, beats_mix=6, matched_hits=728,
                    missed=11496, random_wrong=753, targeted_hits=348, exposure=24, abandoned=24,
                    false_drops=0, weak_hits=174, weak_drop=23, weak_right=17898, weak_old=20118,
                    brier=116641722, mixed=115021666)
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=metrics,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py"),
                       audit_sha256=digest(EXTRA), journal_sha256=digest(RECORDS)),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics, expected))
    for evidence in (base, final):
        status = evidence["formalgen_certification"]
        require(status["accepted"] and status["lean_status"] == KERNEL, "Certification failed")
    return base, final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    verify_pair(source=HERE / "Strategy.lean", theorems=["Strategy."+n for n in THEOREMS],
                files=FILES, proof_ids=IDS, names=NAMES, replay=replay, seal=seal, encode=encode,
                write=parser.parse_args().write)
    print("Verified eight Lean declarations, two receipts and one typed chain.")
