"""Replay old receipts using their exact historical FormalGen auditor in one process.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to preserve an observation for a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded public calibration histories with a one-way memory channel

The old verifier reads the auditor twice, once as a Python import and
once as bytes for its receipt. Supply the SAME verified Git object to
both reads during import. Restore normal Path reads immediately. Never
substitute an expected digest, proof result, axiom list or receipt.
Current FormalGen runs independently in live_memory.py.
"""
from hashlib import sha256
from importlib.util import spec_from_loader
from pathlib import Path
from subprocess import check_output
import sys
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[5]
PATH = 'FORMALGEN/formalgen/lean_certifier.py'
MODULE = 'formalgen.lean_certifier'
NAMES = {MODULE,'FORMALGEN.'+MODULE}
REV = '09df3af8ba3f1368da32d1d8cd172019a3093dee'
PIN = '456432c5387e6a791fd5b2e0dfe5c4a896046f11997e31cf0f40cff3414d79fb'


def main():
    if sys.flags.optimize or sys.argv[1:] not in (['record'],['check']):
        raise SystemExit('Use record or check with assertions')
    key = REV+':THOUGHT/LAB/'+PATH
    raw = check_output(['git','show',key],cwd=LAB)
    if sha256(raw).hexdigest()!=PIN or NAMES.intersection(sys.modules):
        raise ValueError('Invalid historical dependency')
    counts = [0,0]
    class Dependency:
        def find_spec(self,fullname,path=None,target=None):
            if fullname in NAMES:
                return spec_from_loader(fullname,self,origin=key)
        def create_module(self,spec):
            return None
        def exec_module(self,module):
            counts[0] += 1
            module.__file__ = key
            exec(compile(raw,key,'exec'),module.__dict__)
    dependency = Dependency()
    original = Path.read_bytes
    def archived_read(path):
        if path==LAB/PATH:
            counts[1] += 1
            return raw
        return original(path)
    sys.meta_path.insert(0,dependency)
    try:
        with patch.object(Path,'read_bytes',archived_read):
            import merge_cold
            import verifier
    finally:
        sys.meta_path.remove(dependency)
    module = sys.modules[MODULE]
    if (counts[0]!=len(NAMES) or counts[1]<1 or verifier.AUDITOR!=sha256(raw).hexdigest()
        or verifier.certify_lean_source is not module.certify_lean_source
        or any(sys.modules[x].__spec__.origin!=key for x in NAMES)
        or Path.read_bytes is not original):
        raise ValueError('Historical verifier and dependency disagree')
    print('archive',key,verifier.AUDITOR,counts,flush=True)
    merge_cold.main(sys.argv[1])


if __name__=='__main__':
    main()
