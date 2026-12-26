"""Reconstruct the registered outcomes and certify the two finite mechanisms.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measuring residual reliability after contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
import json
import sys

from surfaces import HERE, RECORDS, TAPE, digest, encode, require
from trust import PATHS, RESULT, replay
from tracker import ODDS
from inspect_trust import EXTRA, audit
from diagnostic import diagnose, EXTRA_GAIN

sys.path.insert(0, str(HERE.parents[3]))
from CAT_CAS._lib.compass_verification import checks, verify_pair
from FORMALGEN.formalgen import certify_mechanism_with_evidence

NAMES = ("history", "location")
FILES = [HERE / f"trust_{n}.mechanism.json" for n in NAMES]
IDS = ("trust_history:Trust.scalar_path", "trust_location:Trust.location_gain")
THEOREMS = ("fallback_mass", "center", "average_likelihood", "equal_hit", "scalar_path",
            "mean_floor", "best_common", "location_gain", "sparse", "audit_sum")


def evaluate():
    # Recompute predictions and scores from the sealed counts. Regenerate the
    # complete tape separately with surfaces.py, checked by byte equality.
    return replay(), audit(), diagnose()


def seal(results, mechanisms, direct, connection):
    data, audit_data, diagnostic = results
    counts = data["counts"]
    tape = json.loads(TAPE.read_bytes())["totals"]
    scores = data["scores"]
    main = scores["primary"]
    time = data["timing"]["partial"]
    inp = dict(sites=len(json.loads(RECORDS.read_bytes().splitlines()[0])["zero"])-48)
    require(counts["purchases"] == audit_data["forecasts"]//6, "Comparison count")
    mid = dict(budget=6*counts["purchases"]//audit_data["forecasts"])
    out = dict(levels=len(ODDS))
    for mech, a, b in zip(mechanisms, (inp, mid), (mid, out), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == a and
                dict(mech.object_map()[mech.exit_object].witness) == b, "Numerical boundary")
    require(scores["replace"]["rate"] == scores["shuffle"]["rate"], "Rate control separated")
    facts = dict(**inp, **mid, purchases=counts["purchases"], warmup=counts["warmup"],
                 paired=counts["paired_sensors"], equal=counts["paired_learned"],
                 distinct=counts["distinct_sites"], reference=counts["reference_hits"],
                 sensors=audit_data["sensors"], forecasts=audit_data["forecasts"],
                 rows=audit_data["score_rows"], bad=tape["incorrect"], missing=tape["ambiguous"],
                 reads=tape["reads"], bytes=tape["packet_bytes"], acquisition=time["replacement"]["events"],
                 scramble=time["scramble"]["events"], rate_loss=scores["replace"]["rate"]["totals"]["brier"],
                 acquired_by_current=data["timing"]["current"]["replacement"]["events"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, records_sha256=digest(RECORDS), tape_sha256=digest(TAPE)),
        numerical_tests=checks(facts, dict(sites=16, budget=1, purchases=23040, warmup=512, paired=915,
            equal=915, distinct=792, reference=32, sensors=3072, forecasts=138240, rows=108, bad=0, missing=0,
            reads=100663296, bytes=100663296, acquisition=32, scramble=0, rate_loss=260446878489980,
            acquired_by_current=32)))
    wins = data["paired"]["primary"]
    sampled = diagnostic["values"]
    metrics = dict(**out, main=int(audit_data["primary"]), structural=int(audit_data["replacement"]),
                   primary_devices=main["partial"]["devices"], partial=main["partial"]["totals"]["brier"],
                   current=main["current"]["totals"]["brier"], scalar=main["rate"]["totals"]["brier"],
                   mse=main["partial"]["totals"]["mse"], previous_mse=main["current"]["totals"]["mse"],
                   rate_mse=main["rate"]["totals"]["mse"], correct=main["partial"]["correct"],
                   wrong=main["partial"]["confident_wrong"], held=main["partial"]["abstain"],
                   brier_wins=wins["current"]["brier"]["wins"], mse_wins=wins["current"]["mse"]["wins"],
                   decoy_wins=wins["decoy"]["brier"]["wins"], scalar_wins=wins["rate"]["brier"]["wins"],
                   replacement=scores["replace"]["partial"]["totals"]["brier"],
                   shuffled=scores["shuffle"]["partial"]["totals"]["brier"],
                   value_replace=sampled["replace"]["positive_streams"],
                   value_shuffled=sampled["shuffle"]["positive_streams"],
                   value_primary=sampled["primary"]["positive_streams"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(metrics=metrics, bridge=connection, proof_sha256=direct["sha256"],
                       report_sha256=digest(RESULT), trace_sha256=digest(PATHS), audit_sha256=digest(EXTRA),
                       posthoc_sha256=digest(EXTRA_GAIN), verifier_sha256=digest(HERE / "verify.py")),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics, dict(levels=16, main=1, structural=1, primary_devices=7772,
            partial=1742074366727251, current=1865310314376074, scalar=1641913070915743,
            mse=142782572426821, previous_mse=266713274717701, rate_mse=123944320915743,
            correct=81023, wrong=3577, held=109489, brier_wins=32, mse_wins=32, decoy_wins=32,
            scalar_wins=0, replacement=74034549172805, shuffled=269871538840999,
            value_replace=32, value_shuffled=3, value_primary=1)))
    return base, final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    verify_pair(source=HERE / "Trust.lean", theorems=["Trust."+k for k in THEOREMS],
                files=FILES, proof_ids=IDS, names=NAMES, replay=evaluate, seal=seal, encode=encode,
                write=parser.parse_args().write)
    print("Verified 10 Lean declarations, two evidence receipts and one typed chain.")
