"""Audit sibling capacity and deadline losses from the frozen program and transmissions.

FRAME: readout
OFF-FRAME: sparse changes to a public broadcast on anonymous Lab trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_willow.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, inducing a communication program by testing its effect on identity transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from collections import Counter,defaultdict
from functools import lru_cache

from climb_proof import ROOT,extract_locked_skeleton,certify_lean_source,verify_repair_preserves_lock
from audit_vantage import digest
from verify_willow import original,decode,corpus,TRAIN,DEPLOY


def tied(n):
    return n if n>=2 else 0


@lru_cache(None)
def floor(n,left):
    if not left:
        return 8*tied(n)
    return min(k+tied(k)+tied(n-k)+floor(k,left-1)+floor(n-k,left-1)
               for k in range(n//2+1))


def analyze(tree,packets):
    labels,kids = tree
    size = len(labels)
    down = [0]*size
    catalog = {}
    words = list(zip(*packets))
    paths = [()]*size
    groups = []
    span,need,shaped,witness = ([0]*size for _ in range(4))
    for i in reversed(range(size)):
        key = (labels[i],tuple(down[x] for x in kids[i]))
        down[i] = catalog.setdefault(key,len(catalog))
        g = defaultdict(list)
        for v in kids[i]:
            g[down[v]].append(v)
        groups.extend(l for l in g.values() if len(l)>1)
        span[i] = 1+sum(span[v] for v in kids[i])
        for copies in g.values():
            n = len(copies)
            missing = n-15 if n>16 else 0
            min_tail = sum(tied(max(0,sum(words[v][0]==b for v in copies)-7)) for b in (0,1))
            actual = {w for w,k in Counter(words[v] for v in copies).items() if k>1}
            for result,count in ((need,missing),(shaped,min_tail)):
                # Each permanently tied copy loses its whole subtree.
                # The others still incur the within-subtree lower bounds.
                lower = sorted(result[v] for v in copies)
                result[i] += count*span[copies[0]]+sum(lower[:n-count])
            witness[i] += sum(span[v] if words[v] in actual else witness[v] for v in copies)
    for i,row in enumerate(kids):
        for v in row:
            paths[v] = paths[i]+((down[v],words[v]),)
    unresolved = sum(tied(k) for k in Counter(paths).values())
    budget,hidden,pure,locked,forced,largest = 0,0,0,0,0,0
    for g in groups:
        n = len(g)
        largest = max(largest,n)
        budget += floor(n,8)
        pure += n-1
        forced += n-15 if n>16 else 0
        for b in [0,1]:
            active = [w for i in g if (w:=words[i])[0]==b]
            k = len(active)
            hidden += tied(max(0,k-7))
            for t in range(1,8):
                assert sum(w[t] for w in active)<=1
                active = [w for w in active if not w[t]]
            locked += tied(len(active))
    assert forced<=hidden<=locked<=unresolved
    assert need[0]<=shaped[0]<=witness[0]==unresolved
    return [pure,budget,forced,hidden,locked,need[0],shaped[0],unresolved,largest]


def totals():
    cal = decode('willow_policy.holo',TRAIN)
    live = cal['programs']['live']
    assert all(
        a['rule']==b['rule'] and a['actions']==b['actions']
        for a,b in zip(live,cal['programs']['restricted'],strict=True))
    assert [step['rule'] for step in live]==[[2,0,1,0,9]]+[[1,0,1,0,1]]*7
    deploy = decode('willow.holo',DEPLOY)
    panels = defaultdict(list)
    for row,(info,tree) in zip(deploy,corpus(True),strict=True):
        assert row['arms']['live']==row['arms']['restricted']
        bits = original(info,row['arms']['live'][0],len(tree[0]),0)
        result = analyze(tree,bits)
        panels[info['panel']].append(result)
        if result[-1]>16:
            print(info['path'].split('/')[-1],result)
    for panel,rows in panels.items():
        out = [sum(col) if j<8 else max(col) for j,col in enumerate(zip(*rows))]
        assert out==dict(syntax=[1235,2423,0,0,0,0,0,0,15],
                         records=[2954,11679,417,421,423,1131,1152,1242,182])[panel]
        print(panel,out)


if __name__=='__main__':
    assert __debug__
    pins = {'willow_policy.holo':'a4f6770f337e31ac7ab19db802c7783428a65f6b893ced146eb718029131e117',
            'willow.holo':'00474e9fd26fe4956d55374112fd1835aa2ee7b7f4b30c9ba68929798a6e00b5'}
    for name,pin in pins.items():
        assert digest((ROOT/name).read_bytes())==pin
    totals()
    source = (ROOT/'Willow.lean').read_text()
    lock,key = extract_locked_skeleton(source)
    assert key=='bf7794536ff33cb0346d2850b5cc79aa4be3e2b22b5b8cbdbe43ef0975317ee3'
    mutation = source.replace('2*(1+t) := by','2*t := by')
    assert source!=mutation and not verify_repair_preserves_lock(lock,mutation)[0]
    result = certify_lean_source(source,original_locked_source=lock)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Willow.")==4 and 'sorry' not in result.compiler_output
    print(result.status,result.certificate_sha256,result.compiler_output)
