"""Seal every two-region experiment and a recursive identification certificate.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh design293.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize measurements separating rival order regions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: archived numerical intervals with controlled synthetic remixing
"""
from collections import Counter
from itertools import combinations,permutations,product
from design282 import check,pin,save
from synthesis293 import SLOTS,compile_all,tree,partition,sign,library


def regions():
    out = set()
    for p in permutations(range(3)):
        for m,a,b in product((3,5),(-1,1),(-1,1)):
            d = [s*(1,2,m)[i] for s,i in zip((1,a,b),p)]
            y = [d[i]*d[j] for i,j in SLOTS]
            out.add(''.join(map(str,sorted(range(6),key=y.__getitem__))))
    return sorted(out)


def validate(node,orders):
    if isinstance(node,int):
        return {node}
    w,x,y = node
    a,b = validate(x,orders),validate(y,orders)
    sa,sb = ({sign(w,orders[i]) for i in g} for g in (a,b))
    check(not a&b and len(sa)==len(sb)==1 and sa|sb=={-1,1},"recursive cut")
    return a|b


def run():
    orders = regions()
    raw,n,cuts,table = compile_all(orders)
    check(len(orders)==36 and len(table)==630,"universal coverage")
    base = {}
    for i,j in combinations(range(6),2):
        w = tuple(int(k==i)-int(k==j) for k in range(6))
        base[tuple(sorted(partition(w,orders)))] = w
    full = tree(36,cuts)
    simple = tree(36,base)
    for t in (full,simple):
        check(validate(t["tree"],orders)==set(range(36)),"leaf coverage")
    def forms(t):
        return set() if isinstance(t,int) else {t[0]}|forms(t[1])|forms(t[2])
    used = forms(full["tree"])
    menu = [dict(w=w,recipe=r) for _,_,_,_,w,r in library()[1] if w in used]
    summary = dict(raw=raw,forms=n,partitions=len(cuts),
                   complete=sum((l|r).bit_count()==36 for l,r in cuts),
                   selected=len(set(v["w"] for v in table.values())),
                   costs=dict(Counter(str(len(v["recipe"])) for v in table.values())),
                   depth=full["depth"],direct=simple["depth"])
    print(summary)
    save("seal293.json",dict(inputs={p:pin(p) for p in ("PLAN293.md","synthesis293.py","design293.py")},
         summary=summary,orders=orders,full=full,base=simple,menu=menu,
         plans=[dict(pair=ij,**pr) for ij,pr in sorted(table.items())]))


if __name__=="__main__":
    run()
