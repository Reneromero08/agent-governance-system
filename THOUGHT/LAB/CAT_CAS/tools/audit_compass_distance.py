"""FRAME: calibration. Replay the frozen Commitment Distance search and transfer.

Run from THOUGHT/LAB with python3 -B -m CAT_CAS.tools.audit_compass_distance.
The fit, blind commitment and final audit have separate trust anchors.
"""
from hashlib import sha256

from CAT_CAS._lib import compass_distance as distance
from CAT_CAS._lib import compass_distance_scores as scores
from CAT_CAS._lib.compass_measurements import COMPASS, LIB, Measurements, disk
from CAT_CAS._lib.compass_replay import encode, journal


HOME = COMPASS / "commitment_distance"
PRIOR = COMPASS / "timing_inquiry"
FIT = "fdda811e4c8afeaf640a195def87c540d9e2b6ee6447a49a06fe968375bd7f61"
BLIND = "885207f5bd1403d4b07620228d1c8f0cd8b8528e8f963e8461544b936d5c6de1"
AUDIT = "4b63f45553ba63689df4970066798101f54c81ed49d64a6e7080a85221d026d3"


def check(read=disk):
    graph = Measurements(read)
    frozen = graph.record(HOME / "fit.json", FIT)
    fitted = distance.fit(graph.read(PRIOR / "records.jsonl"), graph.read(PRIOR / "observations.jsonl"))
    graph.compare(HOME / "fit.json", encode(dict(fitted, hashes=frozen["hashes"])))

    public = graph.record(HOME / "blind.json", BLIND)
    paid = graph.read(HOME / "observations.jsonl")
    issued, actions, blind = distance.blind(paid, fitted)
    graph.compare(HOME / "blind.json", encode(dict(blind, hashes=public["hashes"])))
    if sha256(graph.read(HOME / "actions.jsonl")).hexdigest() != actions:
        raise ValueError("Different Distance choices")

    # Only after both commitments and every action match may we open the
    # held-out worlds. Follow the saved source links without importing them.
    original = graph.record(HOME / "audit.json", AUDIT)
    report = graph.record(HOME / "results.json")
    tape = graph.record(HOME / "tape.json")
    if tape["streams"] != list(distance.FRESH):
        raise ValueError("Distance stream IDs differ")
    for key, expected in tape["libraries"].items():
        if sha256(read(LIB / f"compass_{key}.py")).hexdigest() != expected:
            raise ValueError(f"Distance library drift: {key}")
    streams = scores.score(graph.read(HOME / "records.jsonl"), paid, issued, blind)
    graph.compare(HOME / "streams.jsonl", journal(streams))
    data = scores.summarize(streams, blind["menu"], fitted)
    graph.compare(HOME / "results.json", encode(dict(data, hashes=report["hashes"])))
    result = dict(hashes=original["hashes"], training=fitted["commitment"], test=blind["commitment"],
                  criteria=data["criteria"], archive_library=sha256(read(LIB / "compass_recall.py")).hexdigest(),
                  histories=len(streams), groups=len(data["groups"]), test_queries=blind["purchases"],
                  training_queries=len(distance.BANK) * 80 * 4 * len(distance.ROUTES))
    graph.compare(HOME / "audit.json", encode(result))
    graph.verify()
    return result


if __name__ == "__main__":
    receipt = check()
    print(f"commitment_distance OK  {receipt['training_queries']} training  "
          f"{receipt['test_queries']} held out  {receipt['groups']} groups")
    print(receipt["criteria"])
