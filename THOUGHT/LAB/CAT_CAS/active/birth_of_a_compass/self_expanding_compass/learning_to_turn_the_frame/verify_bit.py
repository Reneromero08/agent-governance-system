"""Certify that the 24-state table has the same weights and outcomes as the physical census.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations
"""
from sys import argv
from collections import Counter
from itertools import product
from carry import ROOT,recover,check,seal,digest,hashes
from signed_views import G,INDEX,SAMPLE,compose,conjugate,BACK,ACTIONS
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton,verify_repair_preserves_lock

PIN = '0c5a19862db0ee4f4aa3aa5e62166f16e54d49a1b98fb35866a4f67e72ab3bae'
BIT = '7828f61d1f03dbab6378da4d332502ac5faec178e7efd4a557ba8f156ed4129c'


def census():
    earlier = recover('bit.holo',BIT)
    experiment = recover('wiring.holo',earlier['wiring'])
    hs = [h for h in G if h[0]>0 and compose(h,SAMPLE)==compose(SAMPLE,h)]
    check(len(hs)==6,'Wiring count')
    # Re-derive each class from the sign comparisons on the relative frame.
    count = Counter()
    patterns = {}
    raw = []
    for w,h in enumerate(hs):
        b = BACK[INDEX[h]]
        actuator = compose(h,compose(ACTIONS[2],b))
        k = abs(conjugate(SAMPLE,actuator)[0])
        check(k==(2,4,1)[w//2],'Unexpected comparator')
        for m in G:
            z = compose(b,m)
            agrees = [i for i in range(3) if z[i]*z[(i+1)%3]>0]
            check(len(agrees) in (1,3),'Invalid relative signs')
            i = 3 if len(agrees)==3 else agrees[0]
            target = m[0]*m[1]>0
            check(target==(i==3 or i==w//2),'Wrong reduced decision')
            count[i,w] += 1
            raw.append(i)
    check(count==Counter({q:96 for q in product(range(4),range(6))}),'Incorrect population weights')
    for index,row in enumerate(experiment['classes']):
        labels = {raw[j] for j in row}
        check(len(labels)==1,'Pattern unavailable')
        i = next(iter(labels))
        patterns[index] = i
        check(sorted(j//len(G) for j in row)==sorted(list(range(6))*2),'Conditional frequencies')
        policy = earlier['tests'][0]['rules'][index]
        if i==3:
            check(policy is None,'Bought a redundant calibration')
        else:
            words,tree = policy
            check(words[tree[0]]==(2,4,1)[i],'Wrong comparator choice')
    check(max(n for bits,n in earlier['fixed'])==16*96 and
          earlier['tests'][0]['stats']['forced']==24*96,'Comparison changed')
    return dict(weights=[[i,w,v] for (i,w),v in sorted(count.items())],patterns=sorted(patterns.items()))


def verify(mode):
    src = ROOT/'Bit.lean'
    text = src.read_text()
    skeleton,lock = extract_locked_skeleton(text)
    check(digest(src.read_bytes())==PIN and skeleton.count('PROOF_SLOT:')==2,'Proof changed')
    check(verify_repair_preserves_lock(skeleton,text)[0] and
          not verify_repair_preserves_lock(skeleton,text.replace('some 16','some 17'))[0],
          'Skeleton check')
    verdict = proof(src,['Calibration.bestFixed','Calibration.oneBit'])
    check(verdict['status']=='lean_kernel_verified' and verdict['sha256']==PIN,'Kernel')
    result = census()
    print(len(result['weights']),'equally weighted groups of 96 from',len(result['patterns']),'classes')
    seal('checked_bit.holo',mode,dict(verified=result,proof=verdict,lock=lock,bit=BIT,
                                     sources=hashes('verify_bit.py','signed_views.py')))


if __name__=='__main__':
    verify(argv[1])
