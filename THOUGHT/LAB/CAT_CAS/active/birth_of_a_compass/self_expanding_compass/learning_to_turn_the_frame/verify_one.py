"""Check the conditional theorem and instantiate its premises at three and four ports.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations
"""
from sys import argv
from itertools import permutations
from carry import ROOT,check,seal,digest,hashes
from signed_views import ind,compose
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton,verify_repair_preserves_lock

PIN = 'a64aa4a9a385110ff54256fc53b736b2a73c6288ec86fbf899dba58406055a7c'


def conjugate(a,m):
    backwards = [0]*len(m)
    for i,k in enumerate(m):
        backwards[abs(k)-1] = i+1 if k>0 else -i-1
    return compose(compose(backwards,a),m)


def finite(n):
    ports = range(n)
    worlds = ind.group(n)
    edges = comparisons = observations = stationary = 0
    for a in worlds:
        orbit = {conjugate(a,g) for g in worlds}
        moving = any(abs(j)!=i+1 for i,j in enumerate(a))
        for c in orbit:
            if not moving:
                check(all(abs(j)==i+1 for i,j in enumerate(c)),'Diagonal moved')
                stationary += 1
        if moving:
            for p,q in permutations(ports,2):
                check(any(abs(c[p])==q+1 for c in orbit),'Missing edge')
                edges += 1
                k = next(i for i in ports if i not in (p,q))
                c = next(c for c in orbit if abs(c[p])==k+1)
                flip = tuple((i+1)*(-1 if i==k else 1) for i in ports)
                other = conjugate(c,flip)
                check(other in orbit and other[p]==-c[p] and other[q]==c[q],'Missing tag test')
                comparisons += 1
        # Every signed permutation can serve as C. Verify the algebraic
        # observation of every frame once per C, independently of the orbit.
        for m in worlds:
            p = next(i for i in ports if abs(m[i])==1)
            k = abs(a[p])-1
            answer = m[p]*(1 if a[p]>0 else -1)*m[k]
            check(answer==ind.act(ind.inverse(m),ind.act(a,m))[0],'Row formula')
            observations += 1
    return dict(n=n,edges=edges,tests=comparisons,diagonal=stationary,rows=observations)


def test(mode):
    path = ROOT/'OnePort.lean'
    src = path.read_text()
    skeleton,lock = extract_locked_skeleton(src)
    check(digest(path.read_bytes())==PIN and skeleton.count('PROOF_SLOT:')==3,'Statement changed')
    check(verify_repair_preserves_lock(skeleton,src)[0],'Skeleton mismatch')
    check(not verify_repair_preserves_lock(skeleton,src.replace('theorem recover','theorem other'))[0],
          'Statement change admitted')
    result = proof(path,['OnePort.right_cancel','OnePort.recover','OnePort.diagonal'])
    check(result['sha256']==PIN and result['status']=='lean_kernel_verified','Missing kernel check')
    stats = [finite(n) for n in (3,4)]
    print(stats,flush=True)
    seal('premises.holo',mode,dict(sources=hashes('verify_one.py','signed_views.py'),lock=lock,
                                   theorem=result,tamper_rejected=True,instances=stats))


if __name__=='__main__':
    test(argv[1])
