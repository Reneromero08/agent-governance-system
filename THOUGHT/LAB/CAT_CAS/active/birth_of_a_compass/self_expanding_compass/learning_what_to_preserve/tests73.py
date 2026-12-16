"""Independent controls and checks for a family of symbolic and physical claims.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous agreement grids, public row families, parent program, permitted repairs and sampled witness pairs
VERIFICATION INPUTS: sealed decisions, complete drifts, one substitution anywhere, rival policies and restoration
CARRIER: catalytic_tape
REPRO: python -B run73.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can a reader learn which constraints to preserve during repair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic instruments with an opaque calibration channel and a reversible neural register
"""
from itertools import permutations,product
from math import gcd
from random import Random
from collections import Counter
from worlds73 import school,device,blind,legal,TEST,KINDS,draw
from matrix73 import Universe
from induce73 import learn,relations,stable,proposals
from menu73 import menu
from grade72 import physical

PARENT = [1,-1,1,2,2]


def theory(rule):
    total = 0
    # Agreement count and forbidden gaps come from the same cyclic map.
    for q in range(2,65):
        for d in range(q):
            image = {d*r%q for r in range(q)}
            count = sum(d*r%q==0 for r in range(q))
            assert count==gcd(d,q)
            assert image==set(range(0,q,count))
            total += 1
    print("rate gaps",total)
    rng = Random(732528)
    for q in (9,12,16,18,25):
        _,g,z = device(q,rng,PARENT)
        grid = blind(g,rng)
        color = relations(grid)[rule]
        assert list(color)==[gcd(a-b,q) for a in g for b in g]
        if q==9:
            stream = permutations(range(q))
        else:
            edits,_ = proposals(grid,rule,79791,1500)
            stream = [v for v in edits if v]+[rng.sample(range(q),q) for _ in range(1500)]
        c = Counter()
        for pi in stream:
            passed = stable(color,pi)
            truth = legal([z[i] for i in pi],g)
            c[(passed,truth)] += 1
            assert not passed or truth
            if q in (9,16,25):
                assert passed==truth
        print("size",q,"predicted and physical",dict(c))
    # A sufficient rule need not describe all legitimate permutations.
    g = [4*i%8 for i in range(8)]
    pi = [0,2,4,6,1,3,5,7]
    assert legal(range(8),g) and legal(pi,g)
    assert not stable(relations(blind(g,rng))[rule],pi)
    print("nonbalanced false rejection",pi)
    # Even the entire equality partition at every context can be too
    # weak when the residuals are not linear functions of r.
    q = 5
    pi = [0,3,1,4,2]
    result = []
    for k in (1,2):
        values = [[0]*q for _ in range(q-1)]+[[i*k%q for i in range(q)]]
        def distinct(labels):
            return all(len({(a+b)%q for a,b in zip(labels,v,strict=True)})==q for v in values)
        assert distinct(range(q)) and stable(relations(values)[rule],pi)
        result.append(distinct(pi))
    assert result==[True,False]
    print("outside law",result)


def smoke(rule):
    checked = 0
    for q,k in product(TEST,KINDS):
        case = draw(q,k,0,73012,PARENT)
        U = Universe(case)
        views = U.views(case["salt"])
        rows,fee = menu(U,"learned",rule)
        assert fee["safe"]==fee["distinct"]
        for pi,w,t,c,*sampled in rows:
            missed = U.losses(pi,w)
            assert [a.bit_count() for a in sampled]==[(v&missed).bit_count() for v in views]
        for pi,w in [(U.id,U.first),rows[0][:2],rows[-1][:2]]:
            u,g,z = case["device"]
            f = [(z[j]-u[i])%q for i,j in enumerate(pi)]
            plan = dict(actions=[U.bank[j] for j in w],ok=int(U.losses(pi,w)==0))
            physical(case["task"],(u,g),f,plan)
            checked += 1
    print("pilot physical",checked)


if __name__=="__main__":
    study = learn(school())
    print(study)
    assert study["errors"].count(0)==1
    theory(study["index"])
    smoke(study["index"])
