"""FRAME: calibration. Check both frozen active-query experiments in memory.

Run from THOUGHT/LAB with python3 -B -m CAT_CAS.tools.audit_compass_queries.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from CAT_CAS._lib.compass_paths import study

from CAT_CAS._lib.compass_query_audit import CHALLENGE, SCALE, TIMING, WORLDS, blind
from CAT_CAS._lib.compass_query_scores import report


CAT = Path(__file__).resolve().parents[1]
COMPASS = CAT / "active/birth_of_a_compass"
# Pin the blind receipt separately so scoring data stays closed until the
# commitment and every action have been checked.
CASES = {
    "challenge_memory": (range(1500, 1564), CHALLENGE,
                         "bdaed64757f4ecc6bf9ac215ee7dc0e2301b31bcb98806d53de683166fab5e0c",
                         "07130dc95fb563fef5693d31f9f9ea081a61a89a4a53428169387590a41728ef"),
    "timing_inquiry": (range(1700, 1764), TIMING,
                       "573231d06792b9705e33edb51688feb6884a16772e8dbc8928cc47914c75666f",
                       "24dfae0d4fa07026dc9553896d2d0b72b3aa03f11ba4e50d5fc81322e91ab434"),
}


def pinned(path, expected):
    if path.resolve() != path or not path.is_relative_to(CAT):
        raise ValueError(f"Invalid audit input: {path}")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Changed audit input: {path}")
    return raw


def encode(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("ascii")


def selection(training):
    """Check the frozen training objective, tie break, and matched coin rate."""
    costs = training["totals"]
    if (len(costs) != 7 or training["scale"] != SCALE or
            any(c["n"] != 20480 or c["weighted"] != c["plain"] + SCALE * c["misses"] for c in costs)):
        raise ValueError("Invalid training costs")

    def winner(field):
        return min(range(7), key=lambda i: (costs[i][field], -i))

    coin = [costs[4]["challenge"], costs[4]["standby"]]
    fitted = winner("weighted")
    if (training["threshold"], training["unweighted"], training["coin"]) != (fitted, winner("plain"), coin):
        raise ValueError("Training selection differs")
    return fitted, coin


def check(name):
    streams, policies, blind_hash, audit_hash = CASES[name]
    home = COMPASS / study(name)
    public = json.loads(pinned(home / "blind.json", blind_hash))
    inputs = public["hashes"]
    timing = policies == TIMING
    training = None
    fitted = coin = None
    if timing:
        training = json.loads(pinned(home / "training.json", inputs["training.json"]))
        fitted, coin = selection(training)
        if public["coin"] != coin or public["fitted"] != "fitted":
            raise ValueError("Timing control differs")

    paid = pinned(home / "observations.jsonl", inputs["observations.jsonl"])
    batches, digest, actions = blind(paid, policies, streams, fitted, coin)
    decisions = sum(map(len, batches))
    count_field = "forecasts" if timing else "forecasts_per_method"
    if (public["commitment"] != digest or inputs["actions.jsonl"] != actions
            or public["panels"] != len(batches) or public["policies"] != list(policies)
            or public[count_field] != decisions or decisions != 80 * len(streams) * len(WORLDS) * len(policies)):
        raise ValueError(f"Blind decisions or forecasts differ: {name}")
    pinned(home / "actions.jsonl", actions)

    # These links refer to frozen files. Validate their bytes without
    # importing the predictors, old audits or their historical dependencies.
    audit_raw = pinned(home / "audit.json", audit_hash)
    audit = json.loads(audit_raw)
    result_raw = pinned(home / "results.json", audit["hashes"]["results.json"])
    sources = json.loads(result_raw)["hashes"]
    tape = json.loads(pinned(home / "tape.json", sources["tape.json"]))
    if sources["blind.json"] != blind_hash or tape["streams"] != list(streams):
        raise ValueError("Inconsistent evidence links")
    for mapping in (inputs, audit["hashes"], sources, tape["hashes"], training["hashes"] if timing else {}):
        for relative, expected in mapping.items():
            path = Path(home, relative)
            if relative.startswith("../"):
                path = COMPASS / study(relative[3:])
            pinned(path, expected)
    for key, expected in tape["libraries"].items():
        pinned(CAT / "_lib" / f"compass_{key}.py", expected)
    records = pinned(home / "records.jsonl", tape["records"])
    data = report(streams, policies, records, paid, batches)
    if encode(dict(**data, hashes=sources)) != result_raw:
        raise ValueError(f"Stream scores or criteria differ: {name}")
    counts = (dict(queries=decisions, vectors=2 * decisions) if timing else
              dict(query_decisions=decisions, probability_vectors=2 * decisions, streams=len(streams)))
    receipt = dict(hashes=audit["hashes"], criteria=data["criteria"], commitment=digest,
                   groups=len(policies) * len(data["summary"]), **counts)
    if encode(receipt) != audit_raw:
        raise ValueError(f"Audit receipt differs: {name}")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", metavar="CASE", help=", ".join(CASES))
    for case in parser.parse_args().cases or CASES:
        if case not in CASES:
            parser.error(f"unknown case: {case}")
        result = check(case)
        n = result.get("queries", result.get("query_decisions"))
        print(f"{case} OK  {n} decisions  {2*n} vectors  {result['groups']} groups  "
              f"{result['commitment']}", flush=True)
