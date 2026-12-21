"""Reconstruct only the already consumed acquisition prefix for stopped gate 023.

FRAME: readout
OFF-FRAME: anonymous joint dispatcher tests learned from local measurements
CARRIER: catalytic_tape
REPRO: python3 -B audit_recursive_protocol.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing whether a retained observation causes a second language expansion
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
from audit_recursive_protocol import read_plan
from verify_recursive_protocol import profile,decode,all_forms,match
from audit_vantage import pack,digest,ROOT
import sys


def prefix():
    _,rule,parent = read_plan()
    word = decode(parent)[0]
    # Reconstruct the pilot answers only. No service, learner or holdout is called.
    bank = [profile('training',rule['train_seed'],i,word) for i in range(8)]
    assert all(None not in s for s,f in bank)
    seq = all_forms((1,2))
    counts = Counter(str((len(w),len({i for _,i,_ in w}))) for w in seq)
    assert len(seq)==832
    ledger = []
    for index,w in enumerate(seq[:608],1):
        replies = ''
        for active,flip in bank:
            views = [None]*4
            for sign,i,h in w:
                views[i] = active[i] if h==2 else int(active[i]==0)
            replies += match(views,w,active,flip)
        ledger.append([index,w,replies])
    successes = [k for k,w,reply in ledger if '?' not in reply]
    return dict(source='independent reconstruction of consumed prefix only',
                error='ValueError: joint budget',training=bank,syntax=counts,
                per_rack=dict(local=32,singleton=32,multileaf=608),
                fully_separating_indices=successes,attempts=ledger,
                interrupted_candidate=609,installed=False,holdouts_opened=0)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['record'],['check'])
    result = prefix()
    raw = pack(result)
    path = ROOT/'recursive_stop.json'
    if sys.argv[1]=='record':
        with path.open('xb') as f:
            f.write(raw)
    assert path.read_bytes()==raw
    print(digest(raw),result['syntax'],result['fully_separating_indices'])
