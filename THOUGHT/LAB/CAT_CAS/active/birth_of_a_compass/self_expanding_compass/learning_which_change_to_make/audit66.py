"""Independently exhaust pair offsets on small problems. Check larger claims locally.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, synthetic paired experiments, public unresolved signatures and legal triples
VERIFICATION INPUTS: fresh menus, proofs of collision, every physical fault, matched changes, intervention costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run66.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a rule for choosing what to change after a failed attempt
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from random import Random
from collections import Counter
from source66 import require
from geometry66 import detect,sites
from control66 import matrix


def exhaustive(W,D):
    # Independently pack one byte per triple, with the residues for
    # both settings in its low nibble. Constant shift BEFORE xor.
    n = len(D)
    low = int.from_bytes(bytes([1])*n,"big")
    table = []
    for w in W:
        for h in (1,-1):
            both = []
            for t,u,v in D:
                x = (w>>t)&1
                count = x+((w>>u)&1)+2*((w>>v)&1)
                both.append((h*count,h*(count+x)))
            table.append([int.from_bytes(bytes((a+b)%4+4*((e+b)%4) for a,e in both),"big")
                          for b in range(4)])
    bad = []
    for i,row in enumerate(table):
        for j in range(i+1,len(table)):
            for b,y in enumerate(table[j]):
                z = row[0]^y
                diff = ((z|(z>>1)|(z>>2)|(z>>3))&low).bit_count()
                if diff<3:
                    bad.append((i,j,b,3-diff))
    return bad,2*len(W)*(2*len(W)-1)*2


def verify(W,D,law,code,bad):
    m = 2*len(W)
    if m<=768:
        true,cost = exhaustive(W,D)
        require(true==bad,"all-pairs disagreement")
        return dict(exhaustive_offsets=cost)
    # On large menus use another assignment to blocks and a direct
    # check of every reported collision. No exhaustive timing claim.
    Q = D[:]
    Random(661011).shuffle(Q)
    c = Counter()
    alternative = detect(sites(W,Q),Q,matrix(code),law,c)
    require(alternative==bad,"repartition")
    for i,j,b,d in bad:
        def v(i,q,g):
            return (1-2*(i%2))*sum(a*((W[i//2]>>x)&1) for x,a in zip(q,g))
        hits = sum(any((v(i,q,g)-v(j,q,g))%4!=b for g in ((1,1,2),(2,1,2))) for q in D)
        require(hits==3-d,"wrong witness")
    return dict(repartition_slots=c["hash_slots"]+c["pair_slots"]+c["raw_slots"])


def audit(row,W,D,law,code):
    stats = Counter(verify(W,D,law,code,row["bad"]))
    if row.get("edits"):
        Q = D[:]
        for j,p in row["edits"]:
            Q[j] = tuple(Q[j][i] for i in p)
        stats.update(verify(W,Q,law,code,row["remaining"]))
        if row["decision"]=="edit":
            require(not row["remaining"] and len(row["edits"])>=max(x[-1] for x in row["bad"]),
                    "edit lower bound")
            require(row["plans"][row["arms"]["self"]]["changes"]==
                    [[j,list(x)] for j,(x,y) in enumerate(zip(Q,D)) if x!=y],"repair mismatch")
    return stats
