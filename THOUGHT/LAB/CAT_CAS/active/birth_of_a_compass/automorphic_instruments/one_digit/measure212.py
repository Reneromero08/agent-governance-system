"""Commit 72-term comparison triples and independent direct integrations for the fresh panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh measure212.py match --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band212 import check, committed, options, require, routed
import compare190
import direct208
import reader208
import reference208

FROZEN = ("eleven", "search", "edges", "predictions", "extension", "four", "fifth", "choices")
STAGES = ("wave", "match", "fourth", "direct")
LINKS = ("measure212.py", "wave_audit210.py")


def wave(args):
    cls = compare190.earlier.old.WaveFit
    original = cls.build

    def build(heights, terms, positions, angle, nodes, grid):
        require((heights, terms, positions, angle, nodes) == ((.58,.66),64,208,1.50,1216)
                and len(grid) == 2049 and grid[-1] == 3.75, "Comparison settings drift")
        inst = original(heights, 72, positions, angle, nodes, grid)
        require(len(inst.n) == 72, "Unexpected number of terms")
        return inst

    with patch.object(cls, "build", staticmethod(build)):
        reference208.main(args)


def run(args):
    require(1 <= args.workers <= 4, "Worker count")
    committed(*FROZEN)
    if args.stage in ("fourth", "direct"):
        committed("waves", "matches")
    if args.stage == "direct":
        committed("fourths")
    with routed(reader208, reference208, direct208, extra=LINKS):
        if args.stage == "wave":
            wave(args)
            require(all(f["fit"]["rank"] == 71 for f in check("waves.json")["forms"]), "Wrong comparator")
        elif args.stage == "direct":
            direct208.run(args)
        else:
            reader208.main(args)


if __name__ == "__main__":
    run(options(__doc__, STAGES))
