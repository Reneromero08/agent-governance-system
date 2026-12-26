"""Remove all challenge readings and demand identical proposals.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from test import prescribe, common
from acquire import load
from design import check, HERE
import json


def verify():
    packet = json.loads((HERE/"cases.json").read_text())
    # Never provide the t=15/4 column, prime 5 or the selected prime.
    allowed = [[(*row[:4], None, row[5]) for row in field] for field in load()]
    _, fixed = prescribe(allowed)
    _, joint = common(allowed)
    check(fixed == packet["fixed"] and joint == packet["joint"], "masked proposal drift")
    print("Three exclusions and the positive basis replayed without reserved columns.")


if __name__ == "__main__":
    verify()
