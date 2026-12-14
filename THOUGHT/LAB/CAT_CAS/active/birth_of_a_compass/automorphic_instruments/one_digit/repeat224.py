"""Run the preceding registered drivers with fresh record names and a fixed entry list.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh repeat224.py queries ask --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import runpy
import sys
from unittest.mock import patch

from band224 import scope, version, prior, require, preflight, SEALED, ASSIGNMENTS, FOURTHS

# Use the existing drivers as scripts. Import after setting the band, which
# matters for modules binding constants directly from band220 and band222.
ROUTES = {
    "queries":("ask","profile","clip"), "radius":(None,),
    "shared":("freeze","deliver","respond"),
    "sealed":("match","fourth","deliver","respond","grade","questions","judge","evaluate","verify"),
    "disclose":("paired","stress","original","shared","geometry","cross","single","pooled"),
    "primary":("grade","digits"), "cutoff":("archive","study","verify"),
    "observer":("choose","grade"), "confirm":(None,),
}


def run(name,tail):
    require(name in ROUTES,"Unknown inherited driver")
    stage = tail[0] if tail and not tail[0].startswith("-") else None
    require(stage in ROUTES[name],"Unknown inherited stage")
    blind = (name in ("queries","radius") or (name,stage) in
             (("shared","freeze"),("observer","choose"),("cutoff","archive")))
    with scope(),patch.object(version,"COMMON",(*version.COMMON,"repeat224.py")),version.route():
        preflight(blind and "--write" in tail)
        if not blind:
            prior.committed(*SEALED)
        if stage=="fourth":
            prior.committed(*ASSIGNMENTS)
        if stage in ("deliver","respond"):
            prior.committed(*FOURTHS)
        if name in ("disclose","primary","confirm") or stage in ("grade","judge","questions","evaluate","verify","study"):
            from sealed222 import DECISIONS
            prior.committed(*DECISIONS)
        with patch.object(sys,"argv",[name+"222.py",*tail]):
            runpy.run_module(name+"222",run_name="__main__")


if __name__=="__main__":
    require(len(sys.argv)>1,"Specify one of "+str(tuple(ROUTES)))
    run(sys.argv[1],sys.argv[2:])
