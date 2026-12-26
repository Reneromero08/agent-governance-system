"""Read-only, post-trial counting arguments for the registered E13 instrument."""
from collections import Counter
from itertools import accumulate
from math import isqrt
from pathlib import Path
import sys
from account import load


def control_routes(fields, logs):
    """Explanatory check of the simple control on the already purchased paths."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ledger import priority_certificate
    first = 259681
    for arm in ("cover", "sequential"):
        branches = []
        for v in (0, 2):
            counts = Counter(row["orders"][arm][1] for row in logs
                             if row["nonzero"].get(str(first),[0,1]) == [v,1])
            assert len(counts) == 1
            branches.append(next(iter(counts)))
        if arm == "cover":
            assert branches == [232801,232801]
            continue
        assert branches == [232801,43649]
        rows = [[int(pow(-d, (p-1)//2, p)==1) for p in [first, *branches]] for d in fields]
        counts = Counter(map(tuple, rows))
        assert len(counts)==8 and min(counts.values())==266
        leaves = {"0":dict(answer="cut"), "1":dict(answer="cut")}
        tree = dict(probe=0, then={str(i):dict(probe=i+1, then=leaves) for i in (0,1)})
        assert set(priority_certificate(rows, tree)["cycle"]) == {1,2}
        print("Sequential priority conflict",branches,"smallest public cell",min(counts.values()))


def main():
    # Use integral norm enumeration, with no imports from the policy or compiler.
    limit = 262144
    isprime = bytearray([1])*(limit+1)
    for i in range(2, isqrt(limit)+1):
        if isprime[i]:
            for j in range(i*i, limit+1, i):
                isprime[j] = 0
    hits = {p:set() for p in range(16385,limit+1) if isprime[p]}
    fields = set()
    for d in range(8193,16385):
        if d % 4 == 3:
            n = d
        elif d % 16 in (4,8):
            n = d//4
        else:
            continue
        if any(n % (j*j)==0 for j in range(2,isqrt(n)+1)):
            continue
        fields.add(d)
        # 4p = z^2 + d y^2. Signs do not affect incidence.
        for y in range(1,isqrt(4*limit//d)+1):
            for z in range((d*y)&1,isqrt(4*limit-d*y*y)+1,2):
                p = (z*z+d*y*y)//4
                if p in hits:
                    hits[p].add(d)
    size = sorted(map(len,hits.values()),reverse=True)
    totals = [0]+list(accumulate(size))
    n = len(fields)
    assert n == 2490 and len(hits)==21100 and sum(size)==712614
    # Two untouched principal-only sources agree at zero along every such path.
    adaptive = next(k for k,total in enumerate(totals) if total >= n-1)
    # Distinct binary response columns allow one empty signature and at
    # most k of weight one. All other signatures have at least two ones.
    prepaid = next(k for k,total in enumerate(totals) if total >= 2*(n-1)-k)
    assert adaptive==39 and prepaid==78
    deck = load("screen.json")["test"]["cover"]
    unseen = fields.copy()
    assert len(deck)==len(set(deck))==160
    for index,p in enumerate(deck,1):
        assert unseen & hits[p]
        unseen -= hits[p]
        if index==158:
            assert unseen=={14351,15287}
        if index==159:
            assert unseen=={15287}
    assert not unseen
    print("Most fields at one prime",size[0])
    for k in (adaptive-1,adaptive,prepaid-1,prepaid):
        print(k,"queries at most",totals[k],"principal incidences")
    print("Worst case at least",adaptive,"queries. Prepaid panel at least",prepaid)
    print("The first 158 zeroes still admit 14351, 15287 and their half mixture.")
    data=load("receipts.json.gz")
    control_routes(fields, data["logs"])
    for other in ("fixed","cover","pooled"):
        gaps=[len(r["orders"][other])-len(r["orders"]["sequential"]) for r in data["logs"]]
        signs=Counter((v>0)-(v<0) for v in gaps)
        print("Sequential vs",other,"wins/ties/losses",signs[1],signs[0],signs[-1],
              "range",min(gaps),max(gaps),"net",sum(gaps))
    print("Maximum address",max(p for row in data["logs"] for order in row["orders"].values() for p in order))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    main()
