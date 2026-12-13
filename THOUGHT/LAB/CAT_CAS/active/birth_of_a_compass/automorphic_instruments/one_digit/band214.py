"""Run the inherited panel, search, density control, independent zeros and direct integrals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh band214.py panel --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from contextlib import ExitStack,contextmanager
import subprocess
from unittest.mock import patch

import band212 as template
from digitbase import HERE, require, options
import digitbase
import forecast212
import measure212
from band208 import RULES

LOW,CEILING = 214,216
WIDTH,COUNT = CEILING+30,4*(CEILING-8)+1
JOURNAL = HERE/"t214_integrals.jsonl"
COMMON = ("band214.py","TRANSFER214.md","forecast212.py","measure212.py",*template.COMMON)
FROZEN = ("eleven","search","edges","predictions","extension","sparse")
STAGES = ("panel","search","edges","predict","extend",*measure212.STAGES)


def path(n):
    if n=="t208_integrals.jsonl":
        return JOURNAL.name
    if n.endswith(".json") and "/" not in n:
        require(not n.startswith(("t208_","t210_","t212_")),"Wrong band")
        if not n.startswith("t214_"):
            return "t214_"+n
    return n


def pins(*names):
    return digitbase.pins(*COMMON,*(path(n) for n in names))


def check(n):
    return digitbase.check(path(n))


def finish(name,src,write,**payload):
    file = HERE/path(name)
    require(file.parent==HERE and file.name.startswith("t214_") and not file.is_symlink(),"Output")
    require(not write or not file.exists(),"Use --check to replay")
    digitbase.finish(file.name,src,write,**payload)


def committed(*keys):
    for key in keys:
        name = path(key+".json")
        check(name)
        blob = subprocess.check_output(["git","show","HEAD:./"+name],cwd=HERE)
        require(blob==(HERE/name).read_bytes(),"Uncommitted input "+name)


@contextmanager
def routed(*modules,extra=()):
    def sources(*names):
        return pins(*extra,*names)
    bindings = dict(pins=sources,path=path,check=check,finish=finish,CEILING=CEILING,
                    LOW=LOW,WIDTH=WIDTH,COUNT=COUNT,JOURNAL=JOURNAL)
    with ExitStack() as stack:
        for mod in modules:
            attrs = {k:v for k,v in bindings.items() if hasattr(mod,k)}
            if attrs:
                stack.enter_context(patch.multiple(mod,**attrs))
        yield


def run(args):
    require(1<=args.workers<=4,"Worker count")
    if args.stage in ("panel","search"):
        with patch.object(template,"routed",routed):
            template.run(args)
    elif args.stage in forecast212.STAGES:
        with patch.multiple(forecast212,routed=routed,pins=pins,check=check,finish=finish,committed=committed):
            forecast212.run(args)
    else:
        with patch.multiple(measure212,routed=routed,check=check,committed=committed,FROZEN=FROZEN):
            measure212.run(args)


if __name__=="__main__":
    run(options(__doc__,STAGES))
