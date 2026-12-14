"""Match the written policy to the discovered tree and check its finite theorem.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to construct new questions from individual sensor responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from sys import argv
import re
from probe_history import ROOT,emit,digest,load,check
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton,verify_repair_preserves_lock

PIN = 'e30fd97809c5b1533d997fce9f731cc3b51853f957b57ae1cc960dd7c93a9b09'
TRIAL = '417e7b9f1e33c2857584f5025b784db0c024d1b037c82596595e37804a8e5c77'


def term(tree):
    if type(tree) is int:
        return 'stop '+str(tree)
    fields,edges = tree
    mask = sum(1<<i for i in fields)
    return 'buy '+str(mask)+' '+term(dict(edges)[0])+' '+term(dict(edges)[1])


def prove(mode):
    data = load('development.holo',TRIAL)
    path = ROOT/'Capacity.lean'
    src = path.read_text()
    text = src.split('def policy :=')[1].split('theorem remedy')[0]
    check(' '.join(re.findall(r'buy|stop|[0-9]+',text))==term(data['repair']['tree']),'Wrong tree')
    skeleton,lock = extract_locked_skeleton(src)
    check(digest(path.read_bytes())==PIN and skeleton.count('PROOF_SLOT:')==4,'Proof changed')
    check(verify_repair_preserves_lock(skeleton,src)[0] and
          not verify_repair_preserves_lock(skeleton,src.replace('buy 3\n','buy 1\n'))[0],
          'Skeleton check')
    status = proof(path,['Combine.six','Combine.impossible','Combine.sevenAtoms','Combine.remedy'])
    check(status['status']=='lean_kernel_verified' and status['sha256']==PIN,'Kernel')
    emit('proof.holo',mode,dict(development=TRIAL,proof=status,lock=lock,matched=True))


if __name__=='__main__':
    prove(argv[1])
