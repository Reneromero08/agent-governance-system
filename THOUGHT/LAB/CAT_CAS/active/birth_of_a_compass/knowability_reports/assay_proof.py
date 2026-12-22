"""Post hoc test of a stronger depth claim on the sole qualifying panel.

FRAME: readout
OFF-FRAME: destructive comparison of archived signals with no reset during a decision
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B assay_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, construct adaptive experiments from acquired calibration data
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated consuming reads
"""
from itertools import combinations
from pathlib import Path

from audit_graft import open_record
from alloy_data import data
from assay import TRIPLES,START,MASKS,optimizer
from verify_alloy import Audit
from verify_assay import independent


def main():
    assert __debug__
    seen = set()
    for j in (0,1,2,1):
        data(j,seen)
    files,panels = data(2,seen)
    raw = Path('assay.holo').read_bytes()
    h = open_record(raw,'459be9678683c9d521b56f7a8496fb8f8dd25110302d2c64afe761fde1e3a430',
                    'compass.assay.v1')['assay-optics']
    assert files==h['files']
    panel = panels[2]
    print(files[2]['path'])
    audit = Audit(panel)
    obs = tuple(audit.tests[t] for t in TRIPLES)
    actual = h['results'][2]['plans']['live']
    a,b,c = [e['index'] for e in actual[:3]]
    def used(d):
        return 0 if d is None else (1<<d[0])|used(d[1])|used(d[2])
    device = actual[2]['device']
    needs = used(device) & ~START
    assert not needs & ~(MASKS[b]|MASKS[c])
    assert all(needs & ~m for m in MASKS)
    assert [TRIPLES[i] for i in (device[0],device[1][0],device[2][0])]==[
        (0,1,2),(2,3,4),(2,3,4)]
    print('third measurements', [TRIPLES[device[i][j][0]] for i in (1,2) for j in (1,2)])
    print('distinct required noninitial comparisons',needs.bit_count())
    opt = audit.ceiling()[0]
    print('all',opt,'actual',a,b,c)
    for ids in ((a,b),(a,c),(b,c),(a,b,c)):
        bank = START
        for i in ids:
            bank |= MASKS[i]
        print(ids,independent(obs,bank))
    # Reference reassembly with all old evidence still present.
    bound = min((independent(obs,START|MASKS[a]|m),i) for i,m in enumerate(MASKS))
    print('best retained plus one',bound)
    assert bound[0]>opt==actual[2]['loss']
    # Can an oracle start over with only two passes? Halt on a counterexample.
    score,clear = optimizer(obs)
    for n,(i,j) in enumerate(combinations(range(429),2),1):
        mask = START|MASKS[i]|MASKS[j]
        if score(mask)==opt:
            assert independent(obs,mask)==opt
            print('two from scratch',i,j,opt,'after',n)
            break
        if n%256==0:
            clear()
    else:
        print('all pairs exhausted',n)
    clear()


if __name__=='__main__':
    main()
