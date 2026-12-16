"""Check residue closure and the entire search on separate pilot tasks.

FRAME: bridge
CONSTRUCTION INPUTS: public row families, calibration, ordered representation proposals, current failure slates and a one-record memory
VERIFICATION INPUTS: sealed rankings, unseen transitions, exhaustive plan ordering, all absolute substitutions and page recovery
CARRIER: catalytic_tape
REPRO: python -B run74.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which failed comparisons transfer across representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from random import Random
from blind74 import Panel,Cuts,slate,observed,stamp
from score74 import score
from rank74 import FIXED,select
from orbits74 import active,phases,root


def arithmetic():
    rng = Random(7407)
    for q in range(2,37):
        for a in range(q):
            for b in range(q):
                x = root(a,b,q)
                assert [r for r in range(q) if (a*r+b)%q==0] == (
                    [] if x is None else list(range(x[0],q,x[1])))
        for _ in range(100):
            roots = [root(rng.randrange(q),rng.randrange(q),q) for _ in range(18)]
            ks = phases(roots)
            assert all(0<=k<q for k in ks)
            for r in range(q):
                d = active(roots,r)
                assert any(active(roots,k)&~d==0 for k in ks)
    roots = [(0,2),(1,3)]
    assert all(active(roots,r) for r in (0,1))
    assert 4 in phases(roots) and not active(roots,4)


def pilot():
    parent = [1,-1,1,2,2]
    w = [2,-1,2,1,0,0]
    total = 0
    for q in [8,12,16,18,25]:
        for kind in ("overlap","wide","singles"):
            key = (q,kind,0)
            P = Panel(key,7407,parent,9)
            C = Cuts(P)
            r = dict(key=list(key),public=stamp(P.u.world))
            if P.u.failed:
                ids = slate(P,C)
                data = observed(C,ids)
                x = {k:select([data],v)[0] for k,v in dict(FIXED,learned=w).items()}
                r.update(ids=ids,features=data,choice=x)
                for fam in ids:
                    need = P.form(fam)[0]
                    for j in range(len(P.tables)):
                        for mode in ("shared","split"):
                            live = C.measure(fam,j,mode)[0]
                            whole = P.all
                            for phase in range(q):
                                t = fam*q+phase
                                D = sum(((col>>t)&1)<<i for i,col in enumerate(P.columns(j,mode)))
                                mask = C.literal(t,j,mode)
                                assert mask==C._mask(need,D)
                                whole &= mask
                                total += 1
                            assert live==whole
            C.close()
            P.close()
            score(key,parent,9,w,r,7407)
    print("15 separate pilot panels and",total,"direct phase comparisons")


if __name__=="__main__":
    arithmetic()
    pilot()
