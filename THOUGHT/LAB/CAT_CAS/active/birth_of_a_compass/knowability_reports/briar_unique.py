"""Exact theory check for the price of departing from the induced question.

FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B briar_unique.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing a recurring challenge from surviving models
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from briar_school import School


def check(n):
    lab = School(n)
    indices = {f:i for i,f in enumerate(lab.fs)}
    count = rivals = one_probe = 0
    for v,log in lab.logs.items():
        upper = tuple(b for _,b in lab.step[v])
        for s,(l,h) in enumerate(lab.end[v]):
            if l==h:
                continue
            count += 1
            g = tuple(y if x&~l else y&l for x,y in enumerate(upper))
            other = tuple(y if x!=l else upper[l] for x,y in enumerate(g))
            i,j = indices[g],indices[other]
            assert (v>>i&1) and (v>>j&1)
            assert [x for x in range(lab.u+1) if g[x]!=other[x]]==[l]
            a,b = lab.end[1<<i][s][0],lab.end[1<<j][s][0]
            assert a==l and b&~l
            assert lab.end[v&lab.obs[l][l]][s]==(l,l)
            all_others = v
            for x,row in enumerate(lab.obs):
                if x==l:
                    continue
                t = v&row[g[x]]
                y,z = lab.end[t][s]
                assert y!=z
                assert lab.end[t&lab.obs[l][l]][s]==(l,l)
                rivals += 1
                all_others &= row[g[x]]
            # Every single-action policy that departs pays one more on g.
            assert lab.end[all_others][s][0]!=lab.end[all_others][s][1]
            # Count histories where even the worst case takes just one.
            one_probe += int(all(lab.end[v&t][s][0]==lab.end[v&t][s][1]
                                 for t in lab.obs[l].values() if v&t))
    print(n,count,rivals,one_probe)
    return count


if __name__=='__main__':
    assert __debug__
    assert sum(check(n) for n in (1,2,3))==3040
