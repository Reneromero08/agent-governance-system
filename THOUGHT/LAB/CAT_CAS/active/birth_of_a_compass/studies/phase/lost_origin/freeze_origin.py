"""Lock anonymous stopped paths before revealing their labels for scoring.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset
"""
from origin_source import (HOME, PINS, PANEL, check, digest, journal, read, seal, source_hashes,
                           verify)
from trials_origin import observations

FILES = ["origin_source.py", "four_bits.py", "minimum.json", "lap_law.py", "design.json",
         "observer_origin.py", "trials_origin.py", "freeze_origin.py", "choices.jsonl"]


def lock(write=False):
    g = verify()
    import four_bits
    import lap_law
    four_bits.run(write)
    d = lap_law.run(write)
    raw = b"".join(journal(r) for r in observations(d["detected"]))
    check(len(raw.splitlines()) == 44*PANEL, "Incomplete panel")
    seal("choices.jsonl", raw, write)
    result = dict(hashes=source_hashes(HOME, [*PINS, *FILES]), parent_pins=len(g.pins),
                  paths=44*PANEL)
    seal("frozen.json", result, write)
    print("Paths", digest("frozen.json"), flush=True)
    return result


if __name__ == "__main__":
    import sys
    check(sys.argv[1:] in (["lock"], ["check"]), "Expected lock or check")
    lock(sys.argv[1] == "lock")
