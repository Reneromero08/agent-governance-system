"""Translate the same instruments into a separate 216 to 218 namespace.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh band216.py panel --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from contextlib import contextmanager
import subprocess
from unittest.mock import patch

import band214 as prior
from digitbase import HERE, options, require
import digitbase
import sparse214
import select214

LOW, CEILING = 216,218
WIDTH, COUNT = CEILING+30,4*(CEILING-8)+1
JOURNAL = HERE/"t216_integrals.jsonl"
RULES = prior.RULES
COMMON = ("band216.py","TRANSFER216.md",*prior.COMMON)
STAGES = ("panel","search","edges","predict","extend","sparse","select")
SEALED = (*prior.FROZEN,"selection","queue","policy")


def path(name):
    if name=="t208_integrals.jsonl":
        return JOURNAL.name
    if name.endswith(".json") and "/" not in name:
        require(not (name[0]=="t" and name[1:4].isdigit() and not name.startswith("t216_")),"Wrong band")
        if not name.startswith("t216_"):
            return "t216_"+name
    return name


def check(n):
    return digitbase.check(path(n))


def pins(*names):
    return digitbase.pins(*COMMON,*(path(n) for n in names))


def finish(name,src,write,**payload):
    f = HERE/path(name)
    require(f.parent==HERE and f.name.startswith("t216_") and not f.is_symlink(),"Foreign output")
    require(not write or not f.exists(),"Replay existing records with --check")
    digitbase.finish(f.name,src,write,**payload)


def committed(*keys):
    for k in keys:
        f = path(k+".json")
        check(f)
        require(subprocess.check_output(["git","show","HEAD:./"+f],cwd=HERE)==(HERE/f).read_bytes(),
                "Uncommitted "+f)


@contextmanager
def routed(*mods,extra=()):
    with patch.multiple(prior,LOW=LOW,CEILING=CEILING,WIDTH=WIDTH,COUNT=COUNT,JOURNAL=JOURNAL,
                        path=path,check=check,pins=pins,finish=finish,committed=committed):
        with prior.routed(*mods,extra=extra):
            yield


def run(args):
    require(1<=args.workers<=4,"Worker count")
    if args.stage in ("sparse","select"):
        mod = sparse214 if args.stage=="sparse" else select214
        with routed(mod):
            mod.run(args)
    else:
        if args.stage not in STAGES:
            committed(*SEALED)
        with routed():
            prior.run(args)


if __name__=="__main__":
    run(options(__doc__,STAGES))
