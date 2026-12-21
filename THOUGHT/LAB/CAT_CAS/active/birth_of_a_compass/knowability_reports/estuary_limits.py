"""Independent structural audit of the frozen handoffs. No controller edits.

FRAME: readout
OFF-FRAME: reconstructing past populations after an irreversible handoff
CARRIER: catalytic_tape
REPRO: python3 -B estuary_limits.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating and transferring relations between observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite populations of anonymous junctions, no hardware claim
"""
from collections import Counter
import json
import sys

from audit_vantage import ROOT,pack,open_record
from audit_graft import seal
from estuary_check import cases

PIN = '97b7a375aa727bfc7f150e85eea0527b18abeedb9c7a61d4333c4b0d5b38167c'


def band(state,p,y):
    left,right = p
    n = right.bit_count()
    if state is None:
        return left,right,0,left.bit_count(),0,n,1,y,y
    first,old,L,U,l,u,e,a,b = state
    R = y-(left&~old).bit_count()
    K = y+(old&~left).bit_count()
    if e==1:
        L,U = max(L,a-u),min(U,b-l)
        a,b = a-K,b-R
    else:
        L,U = max(L,a+l),min(U,b+u)
        a,b = a+R,b+K
    l,u = max(0,R-u,y-left.bit_count()),min(n,K-l,y)
    return first,right,L,U,l,u,-e,max(a,L-e*(l if e<0 else u)),min(b,U-e*(u if e<0 else l))


def fits(state,x,z):
    A,B,L,U,l,u,e,a,b = state
    s,t = (x&A).bit_count(),(z&B).bit_count()
    return L<=s<=U and l<=t<=u and a<=s+e*t<=b


def accepts(library,program,w,x,z):
    word = x+(z<<w)
    for mask,idx in program:
        local = rank = 0
        for i in range(2*w):
            if mask>>i&1:
                local += ((word>>i)&1)<<rank
                rank += 1
        n,table = library[idx]
        assert rank==n
        if not table>>local&1:
            return False
    return True


def view(W,w):
    return [sorted({row[i//w]>>(i%w)&1 for row in W}) for i in range(2*w)]


def invoice(p,x,y):
    return (x&p[0]).bit_count()+(y&p[1]).bit_count()


def run(mode):
    assert __debug__ and mode in ('record','check')
    library = open_record((ROOT/'estuary.holo').read_bytes(),PIN,'compass.estuary.v1')['library']
    lines = (ROOT/'estuary_stream.jsonl').read_text().splitlines()
    totals,examples = {},{}
    for j,((tag,w,banks,menus),line) in enumerate(zip(cases(),lines,strict=True)):
        r = json.loads(line)
        assert r['banks']==list(banks)
        stats = totals.setdefault(tag,Counter())
        domain = range(1<<w)
        paths = {(x,x):[x] for x in domain}
        code = None
        for i,(ev,proofs,menu) in enumerate(zip(r['events'],r['certificates'],menus,strict=True)):
            p,y = tuple(ev['p']),ev['y']
            assert p in menu and y==invoice(p,banks[i],banks[i+1])
            code = band(code,p,y)
            history = {}
            for (x,u),prefix in paths.items():
                for z in domain:
                    history.setdefault(invoice(p,u,z),{})[x,z] = prefix+[z]
            paths = history[y]
            stored = {(x,z) for x in domain for z in domain
                      if accepts(library,ev['program'],w,x,z)}
            compact = {(x,z) for x in domain for z in domain if fits(code,x,z)}
            assert paths.keys()==stored==compact and len(stored)==ev['size']
            stats['exact_boundaries'] += 1
            new = banks[i+1]
            for goal,(reply,a,changed) in proofs.items():
                s = int(goal)
                alt = history[reply]
                assert reply!=y and view(paths,w)==view(alt,w)
                twin = alt[a,new]+list(banks[i+2:])
                assert twin[i+1:]==list(banks[i+1:])
                assert (twin[0]&s).bit_count()!=(banks[0]&s).bit_count()
                assert [t for t,h in enumerate(r['events']) if
                        invoice(h['p'],twin[t],twin[t+1])!=h['y']]==[i]
                stats['all_pairs'] += 1
                if goal in r['counts']:
                    stats['solved_pairs'] += 1
                    stats['changed'] += int(changed)
                    if r['counts'][goal][0]>=5 and tag!='forced':
                        examples[f'{j}/{i}/{s}'] = dict(original=banks,twin=twin)
        for s,ans in enumerate(r['replies'],1):
            assert sorted({(x&s).bit_count() for x in domain if (x,banks[-1]) in paths})==ans
    print(totals)
    print(examples)
    seal('estuary_limits.json',pack(dict(stats=totals,examples=examples))+b'\n',mode=='record')


if __name__=='__main__':
    run(sys.argv[1])
