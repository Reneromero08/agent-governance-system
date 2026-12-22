"""Check the one-extra-state reduction and its post hoc counterexamples.

FRAME: readout
OFF-FRAME: scalar cost returned on ordered binary trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_selvedge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discovering which substitutions preserve experimental cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from itertools import product

from climb_proof import ROOT, extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock
from audit_vantage import open_record
from verify_selvedge import KIND
from selvedge import encode
from selvedge_bench import balanced


def triggers(model, tree):
    # A tag is present exactly when the last join used a specified pair.
    # For any one fixed pair this needs one extra copy of its output state.
    stack, hits = [], set()
    for c in tree:
        if c in '01':
            q,w = model['leaves'][int(c)]
            stack.append((q,w,None))
        else:
            (b,v,y),(a,u,x) = stack.pop(),stack.pop()
            if x is not None and x==y:
                hits.add(x)
            q,w = model['joins'][a][b]
            stack.append((q,u+v+w,(a,b)))
    (_,bill,_), = stack
    return bill,hits


def shadow(data):
    for name, arms in data['panels'].items():
        run = arms['live']
        model, reps = (run['program'][k] for k in ('model','reps'))
        k = len(reps)
        pending = set(product(range(k),repeat=2))
        def test(t,w):
            bill,hits = triggers(model,t)
            assert bill==w
            pending.difference_update(hits)
        for row in arms.values():
            for t,w in row['memo']:
                test(t,w)
        before = len(pending)
        for row in arms.values():
            for (_,_,word),(w,c) in zip(data['inputs'],row['jobs'],strict=True):
                test(balanced(encode(word,c)),w)
        for i,j in sorted(pending):
            block = reps[i]+reps[j]+'+'
            _,hits = triggers(model,block+block+'+')
            assert (i,j) in hits
        print(name,before,len(pending),'of',k*k,'first',min(pending,default=None))
        assert (before,len(pending))=={3:(8,0),6:(32,22),12:(133,118),20:(367,355)}[k]


if __name__=='__main__':
    assert __debug__
    raw = (ROOT/'selvedge.holo').read_bytes()
    pin = 'b2337c650d53d51cd0d824e61094522650d0eb946f38913d957ee89f01392a66'
    shadow(open_record(raw,pin,KIND))
    src = (ROOT/'Selvedge.lean').read_text()
    lock,key = extract_locked_skeleton(src)
    assert key=='c8201a4f3e9d7382d4d5860fa519dd68545977590e45f04aa755033bac247d29'
    altered = src.replace('bill m t = bill n t','bill m t = bill n t + 1')
    assert altered!=src and not verify_repair_preserves_lock(lock,altered)[0]
    res = certify_lean_source(src, original_locked_source=lock)
    assert res.passed and res.status=='lean_kernel_verified'
    assert res.compiler_output.count("'Selvedge.")==1 and 'sorry' not in res.compiler_output
    print(res.status,res.certificate_sha256,res.compiler_output)
