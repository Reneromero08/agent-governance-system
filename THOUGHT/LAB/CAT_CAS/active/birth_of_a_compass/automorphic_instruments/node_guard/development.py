"""Replay the historical miss using only its twelve original inputs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B development.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import numpy as np

from guardbase import finish, options, pins, require
import base41
from profiles import SOURCE, BoundedContour, reconstruct
from enclose import Sine, T, scan, isolate
from check_guard import Enclosure, validate
from run_guard import probe
from fit47 import Locked


def run(write):
    old = "../hidden_47/"
    src = pins("development.py", *SOURCE, "run_guard.py", "enclose.py", "check_guard.py",
               old+"probe.py", *(old+name+".json" for name in
                                 ("fits", "prefixes", "references", "probe_fourth")))
    def archive(name):
        return base41.load(old+name+".json")
    row = archive("fits")["rows"][8]
    packet = np.asarray(archive("prefixes")["packets"][8], float)
    # Isolate this one documented development example from the new score.
    frozen = archive("probe_fourth")["rows"][8]["three"]
    locked = Locked([*packet, *np.clip(row["raw"]["three"], -2., 2.)], row["r"], 538124)
    require(probe(locked.values, 4) == frozen, "Old probe changed")
    b = reconstruct(packet, row["r"], row["raw"]["three"], BoundedContour.build(1.5, 1216))
    wave = Sine(b)
    result = scan(wave, True)
    roots = isolate(wave, result, 4)
    validate(Enclosure(b), result, roots, True)
    refs = next(x for x in archive("references")["forms"] if x["index"] == 1)["searches"][1]["zeros"]
    delta = [abs(a-float(t)) for a, t in zip(roots["roots"], refs, strict=True)]
    print("Original", frozen["original"], "reconstructed", roots["roots"], "gaps", delta)
    finish("development.json", src, write, index=1, packet=8, prior=frozen, finite=roots, b=b,
           screen=result, error=delta, common_endpoint=list(wave(62*T//32)))


if __name__ == "__main__":
    run(options(__doc__).write)
