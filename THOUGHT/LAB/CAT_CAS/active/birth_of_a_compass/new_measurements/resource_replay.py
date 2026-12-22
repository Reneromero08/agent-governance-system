#!/usr/bin/env python3
"""Replay the Compass resource experiments. Check mode never writes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -W error resource_replay.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish shared influence from absolute capacity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic observers and priced interventions, no hardware claim
Research-Gate: diagnostic retrospective replay only, no optimization
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import resource_bound
import resource_live
import resource_static

HERE = Path(__file__).resolve().parent
RECEIPT = HERE / "resource_receipt.json"


def verify(bound, static, live):
    assert bound["triples"] == 12442
    for kind in ("structured", "slack", "fresh"):
        for policy in ("Next", "Open", "best"):
            assert bound[kind][policy + "_history"] <= bound[kind][policy + "_mean"]
    s = static["structured"]["scores"]
    assert s["recovered"] == s["identical"] == 32 and s["falsegroup"] == 0
    assert s["alias_fit"] == s["overt_falsify"] == s["repeat_fit"] == 128
    assert s["alias_falsify"] == s["redistributed_falsify"] == 0
    assert static["redistributed"]["scores"] == {
        "pairs": 3072,
        "abstain": 31,
        "wrong": 1,
        "recovered": 0,
    }
    for results in live.values():
        for mode, totals in results.items():
            assert totals["charged"] == totals["supply"] - totals.get("remain", 0)
            if mode in ("live", "twin", "drain"):
                assert (
                    totals["group"] == 32
                    and totals["pred"] == 3072
                    and totals.get("miss", 0) == 0
                )
        assert results["silent"]["abstain"] == 32
        assert results["drain"]["exact"] == results["direct"]["exact"] == 32
        assert results["live"]["charged"] == results["twin"]["charged"]
        assert results["direct"].get("remain", 0) == 0


def main():
    if not __debug__:
        raise RuntimeError("Replay needs assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument(
        "--record", action="store_true", help="create a missing receipt once"
    )
    args = parser.parse_args()
    start = perf_counter()
    files = (
        "resource_replay.py",
        "resource_static.py",
        "resource_bound.py",
        "resource_live.py",
        "experiment.py",
        "rig.py",
        "invent.py",
        "../shared_world/observer.py",
        "../intervention_calibration/walk.py",
        "../shared_world/results.json",
        "../selective_resolution/faults.json",
        "../selective_resolution/run.py",
    )
    pins = {name: sha256((HERE / name).read_bytes()).hexdigest() for name in files}
    bound = resource_bound.run()
    static = resource_static.run()
    live = resource_live.run()
    verify(bound, static, live)
    data = (
        json.dumps(
            {"sources": pins, "bound": bound, "static": static, "live": live},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    if args.record:
        with RECEIPT.open("x", encoding="utf-8") as stream:
            stream.write(data)
    elif RECEIPT.read_bytes() != data.encode():
        raise ValueError("Receipt or source mismatch")
    print(
        "PASS",
        sha256(data.encode()).hexdigest(),
        round(perf_counter() - start, 2),
        "seconds",
    )


if __name__ == "__main__":
    main()
