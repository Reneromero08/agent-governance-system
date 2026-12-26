"""Check the blind checkpoint without evaluating hidden outcomes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_trust.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
"""
import argparse

from trust_source import COMPASS, HOME, check, digest, read, rows, verify
import moments

LOCK = "48b297c1efeb2d6cc27de15008b4c60595474cb5a2325dd53acd5aedac4bedf1"


def run():
    check(digest("lock.json") == LOCK, "Forecast lock changed")
    graph = verify()
    graph.record(COMPASS/HOME.name/"lock.json", LOCK)
    graph.verify()
    moments.run()
    data = read("lock.json")
    n = 2*data["pairs"]*data["length"]
    fleet = rows("decisions.jsonl")
    check([d["panel"] for d in fleet] == list(range(1500000, 1500032)), "Fleet")
    check(len(fleet[0]["broadcasts"]) == n == 3072 and
          all(not d["broadcasts"] for d in fleet[1:]), "Messages")
    check(data["trials"] == n*1280 and data["message_bits"] == 7*n and
          data["tape_bytes"] == n*(288+31*40)*132, "Costs")
    print("Verified blind lock", LOCK, "events", n, "pinned inputs", len(graph.pins))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check",))
    parser.parse_args()
    run()
