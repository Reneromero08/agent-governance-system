"""Replay old receipts with all Python companions of their original Git auditor.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes

The live checker runs in a separate unmodified interpreter. Mixing new
equation_lock_sha256 imports with the original certifier fails at import.
Read the historical package using Git objects without a second checkout.
"""
from functools import lru_cache
from importlib.util import spec_from_loader
from pathlib import Path
from runpy import run_path
from subprocess import check_output
from unittest.mock import patch
import sys
from archived_reader import LAB,REV,NAMES

TREE = 'ce968b40e5f070d3e4812bc7d1f5e533052e4cfc'
DIR = 'FORMALGEN/formalgen/'
GIT = REV+':THOUGHT/LAB/'+DIR
ROOTS = ('formalgen','FORMALGEN.formalgen')


def target(name):
    for prefix in ROOTS:
        if name==prefix or name.startswith(prefix+'.'):
            return name[len(prefix):].lstrip('.').replace('.','/')


@lru_cache(maxsize=None)
def blob(key):
    return check_output(['git','show',key],cwd=LAB)


class Package:
    def find_spec(self,fullname,path=None,target_module=None):
        stem = target(fullname)
        if stem is None or fullname in NAMES:
            # The certifier itself is loaded and double-checked by archived_reader.
            return None
        key = GIT+(stem or '__init__')+'.py'
        return spec_from_loader(fullname,self,origin=key,is_package=not stem)

    def create_module(self,spec):
        return None

    def exec_module(self,module):
        key = module.__spec__.origin
        module.__file__ = str(LAB/DIR/key[len(GIT):])
        exec(compile(blob(key),key,'exec'),module.__dict__)


def main():
    if sys.argv[1:]!=['check'] or sys.flags.optimize:
        raise SystemExit('Use check with assertions')
    if check_output(['git','rev-parse',GIT[:-1]],cwd=LAB).decode().strip()!=TREE:
        raise ValueError('Package tree changed')
    if any(target(m) is not None for m in sys.modules):
        raise ValueError('Need a new interpreter')
    finder = Package()
    read = Path.read_text
    def companion(p,*args,**kwargs):
        if p.parent==LAB/DIR and p.name=='compass_pins.json':
            return blob(GIT+p.name).decode('utf-8')
        return read(p,*args,**kwargs)
    sys.meta_path.insert(0,finder)
    try:
        with patch.object(Path,'read_text',companion):
            run_path('reliable_history.py',run_name='__main__')
        origins = {m:v.__spec__.origin for m,v in sys.modules.items() if target(m) is not None}
        if not all(o.startswith(GIT) for o in origins.values()) or not NAMES<=origins.keys():
            raise ValueError('Mixed package versions')
        print('historical package',TREE,len(origins),flush=True)
    finally:
        sys.meta_path.remove(finder)


if __name__=='__main__':
    main()
