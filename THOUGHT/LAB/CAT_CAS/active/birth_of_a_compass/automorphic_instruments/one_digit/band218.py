"""Translate the same instruments into a separate 218 to 220 namespace.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh band218.py panel --check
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
import queue216
import policy216

LOW, CEILING = 218,220
WIDTH, COUNT = CEILING+30,4*(CEILING-8)+1
JOURNAL = HERE/"t218_integrals.jsonl"
RULES = prior.RULES
COMMON = ("band218.py","TRANSFER218.md","TRANSFER216.md","band216.py","queue216.py","policy216.py",
          "rules218.py","SelectivePrefix.lean","t218_rules.json",*prior.COMMON)
STAGES = ("panel","search","edges","predict","extend","sparse","select","queue","policy")
SEALED = (*prior.FROZEN,"selection","queue","policy","strategy")


def path(name):
    if name=="t208_integrals.jsonl":
        return JOURNAL.name
    if name.endswith(".json") and "/" not in name:
        require(not (name[0]=="t" and name[1:4].isdigit() and not name.startswith("t218_")),"Wrong band")
        if not name.startswith("t218_"):
            return "t218_"+name
    return name


def check(n):
    return digitbase.check(path(n))


def pins(*names):
    return digitbase.pins(*COMMON,*(path(n) for n in names))


def finish(name,src,write,**payload):
    f = HERE/path(name)
    require(f.parent==HERE and f.name.startswith("t218_") and not f.is_symlink(),"Foreign output")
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
    if args.stage == "panel":
        committed("rules")
        for document in ("TRANSFER218.md","TRANSFER216.md"):
            require(subprocess.check_output(["git","show","HEAD:./"+document],cwd=HERE)
                    ==(HERE/document).read_bytes(),"Changed registration")
    if args.stage in ("queue","policy"):
        with routed(queue216,policy216),patch.multiple(queue216,committed=committed,routed=routed):
            (queue216 if args.stage=="queue" else policy216).run(args)
    elif args.stage in ("sparse","select"):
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
