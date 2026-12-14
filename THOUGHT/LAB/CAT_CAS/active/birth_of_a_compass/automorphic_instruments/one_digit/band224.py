"""Apply the sealed observers on 224 to 226 with distinct forecast and comparison stages.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh band224.py panel --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from contextlib import contextmanager
from hashlib import sha256
from unittest.mock import patch

import band222 as version
from band222 import prior
import digitbase
from digitbase import HERE, options, require

LOW, CEILING = 224, 226
WIDTH, COUNT = CEILING+30, 4*(CEILING-8)+1
JOURNAL = HERE/"t224_integrals.jsonl"
COMMON = ("band224.py", "TRANSFER224.md", *version.COMMON)
REGISTRATION = "0f59395fc0ed32848a3bd7f40b4a00681ec40cf750408e33f2f5780c9a4b264a"
SEALED = (*version.SEALED,"synthesis","adaptive","trials")
ASSIGNMENTS = ("matches","queue_matches","midpoint_matches","vertex_matches","profile_matches","masked_matches")
FOURTHS = tuple(k.replace("matches","fourths") for k in ASSIGNMENTS)


def path(name):
    if name in ("t208_integrals.jsonl", "t218_integrals.jsonl", "t220_integrals.jsonl", "t222_integrals.jsonl"):
        return JOURNAL.name
    if name in ("rules.json", "t218_rules.json"):
        return "t218_rules.json"
    if name.endswith(".json") and "/" not in name:
        if name.startswith("t224_"):
            return name
        require(not (name[0]=="t" and name[1:4].isdigit()),"Wrong band")
        return "t224_"+name
    return name


def finish(name,src,write,**data):
    f = HERE/path(name)
    require(f.parent==HERE and f.name.startswith("t224_") and not f.is_symlink(),"Foreign output")
    require(not write or not f.exists(),"Use --check to replay")
    if f.name=="t224_profile.json":
        data["scope"] = "Registered profile rescue and fixed control. Global search from 8 to 226."
    digitbase.finish(f.name,src,write,**data)


def preflight(write):
    require(sha256(prior.frozen("TRANSFER224.md")).hexdigest()==REGISTRATION,"Registration drift")
    if write:
        for k in ("waves","weights","direct","gauge","results",*ASSIGNMENTS,*FOURTHS):
            require(not (HERE/path(k+".json")).exists(),"Comparisons have begun")
        require(not JOURNAL.exists(),"Direct journal started")


@contextmanager
def scope():
    # Enter before importing any previous driver that binds band settings.
    with patch.multiple(version,LOW=LOW,CEILING=CEILING,WIDTH=WIDTH,COUNT=COUNT,
                        JOURNAL=JOURNAL,COMMON=COMMON,path=path,finish=finish,
                        preflight=preflight,REGISTRATION=REGISTRATION):
        with version.route():
            yield


def run(args):
    with scope():
        preflight(args.write and args.stage in prior.PRE)
        if args.stage in prior.POST:
            prior.committed(*SEALED)
        if args.stage=="fourth":
            prior.committed(*ASSIGNMENTS)
        if args.stage in ("weights","fold","direct"):
            prior.committed(*ASSIGNMENTS,*FOURTHS)
        version.run(args)


if __name__=="__main__":
    run(options(__doc__,(*prior.PRE,*prior.POST)))
