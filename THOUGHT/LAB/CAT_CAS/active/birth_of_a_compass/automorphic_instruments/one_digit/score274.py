"""Coverage over all equal pairs. Contrast and detector drift are separate outputs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify274.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish spatial drift from a detector fault with one arbitrary reading
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived odd Picard fits and prior windows only
OFF-FRAME: calibrated log channels and synthetic interventions on the same measurements
"""
from itertools import combinations, product
from collections import Counter
import json
from flint import arb, ctx
from field273 import up, down
from peel227 import need, lock, encoded, save, mode
from switch274 import observe

T = 10**12
E = 24*T//1000
SLACK = 100  # tolerance for a truncated pure wave in drift ticks


def box(bounds):
    a,b = bounds
    return arb(a)+arb((arb(b)-a)/2, (arb(b)-a)/2)


def read_fields():
    data = json.loads(lock("fields274.json"))
    return [[[box(v)/data["scale"] for v in h] for h in row] for row in data["rows"]]


def combine(a,b):
    return [[x+y for x,y in zip(u,v,strict=True)] for u,v in zip(a,b,strict=True)]


def contrasts(w, k):
    out = []
    for p,q in w:
        a,b = abs(p+k*q), abs(p-k*q)
        need(a > 0 and b > 0, "nonfinite input")
        out.append((a/b).log()*T)
    return out


def tick(x):
    v = down(x+arb(1)/2)
    need(abs(x-v) < 1, "rounding fee")
    return v


def signal(x, floor=SLACK):
    need(abs(x) > 4*E+floor or abs(x) < 4*E+floor, "boundary needs more precision")
    return int(abs(x) > 4*E+floor)


def counts(laws, rows, k):
    pure = [contrasts(w, k) for w in rows]
    bound = max(up(abs(a-b)) for a,b in pure)
    need(bound+2 < SLACK, "pure drift too large")
    masks = [set(),set(),set()]
    nominal = 0
    interference, paired = 0, []
    worst = (0,None)
    gaps = []
    for i,j in combinations(range(len(rows)), 2):
        c = contrasts(combine(rows[i], rows[j]), k)
        d = c[0]-c[1]
        f = d-(pure[i][0]-pure[i][1])
        # Under the faulty single, choose b=mixed-pure. Under simultaneous
        # mixture and fault, negate this b. Each gives an exact forward clone.
        if signal(d):
            masks[0].add((i,j))
        if signal(f):
            masks[1].add((i,j))
        if signal(d) and signal(f):
            masks[2].add((i,j))
        nominal += int(abs(d) > 2*E+SLACK)
        gaps.append(down(abs(d)))
        if abs(d) > worst[0]:
            worst = (down(abs(d)),[i,j])
        if (i,j)==(4,5):
            interference = [down(abs(d)),up(abs(d))]
        paired.append((i,j,tuple(map(tick,c))))
    # No modeled gain or label is visible to the decoder. One of every nine
    # raw pairs contains an arbitrary port error on a schedule fixed by row.
    tests = Counter()
    evaluated = 0
    def challenge(wave,bias,expected,case,n):
        nonlocal evaluated
        call = 0
        def read(i):
            nonlocal call
            h = i//2
            ideal = (1 if i%2 == 0 else -1)*wave[h]+bias[h]
            common = (n+3*call)*907
            noise = E//2 if (call*17+n)%5 < 2 else -E//2
            a,b = common+ideal+noise,common-noise
            if call == n%9:
                jump = [E//2, 2*E, 10**22, -10**22, 1, -E, -2*E][(n//9)%7]
                if (n//63)%2:
                    a += jump
                else:
                    b -= jump
            call += 1
            return a,b
        result, j = observe(read,laws,E,force=True)
        truth = [2*(t[0]-t[1]) for t in (wave,bias)]
        need(call==9 and all(l<=x<=u for (l,u),x in zip(result,truth,strict=True)), "lost truth")
        flags = tuple(l > 2*SLACK or u < -2*SLACK for l,u in result)
        need(all(not f or possible for f,possible in zip(flags,expected,strict=True)), "false flag")
        for f,x in zip(flags,truth,strict=True):
            need(f or abs(x) <= 8*E+2*SLACK, "missed robust flag")
        tests[case+"_"+str(int(flags[0]))+str(int(flags[1]))] += 1
        evaluated += 1
    zero = (0,0)
    for n,c in enumerate(pure):
        challenge(tuple(map(tick,c)),zero,(0,0),"single",n)
    for n,(i,j,c) in enumerate(paired):
        u = tuple(map(tick,pure[i]))
        b = (c[0]-u[0],c[1]-u[1])
        need(all(u[h]+b[h] == c[h] for h in (0,1)), "forward clone")
        challenge(c,zero,(1,0),"sum",n)
        challenge(u,b,(0,1),"mimic",n)
        challenge(c,(-b[0],-b[1]),(1,1),"cancel",n)
    return (dict(gain=k, pure_max=bound, guaranteed=[len(m) for m in masks], noiseless=nominal,
                 pair45=interference, largest=worst, median=sorted(gaps)[len(gaps)//2],
                 challenged=evaluated, tests=dict(tests), forward_clones=len(paired)),
            masks)


def windows(k):
    # Infinite-wave test with the first eight stored simplicity boxes.
    from sentinel273 import response
    base, boxes, walls = [json.loads(lock(s+"271.json"))["rows"][:8]
                          for s in ("field","tight","wall")]
    rows = []
    for b,x,w in zip(base,boxes,walls,strict=True):
        need(b["seed"]==x["seed"]==w["seed"] and x["simple"] and w["inside"],"window")
        rows.append(([response(b,h,True) for h in (7,8)], [k*arb(t)/T for t in x["mode13"]]))
    results = []
    for i,j in combinations(range(8),2):
        (a,x),(b,y) = rows[i],rows[j]
        ranges = []
        for h in (0,1):
            qs = [(u*r+v*s)/(u+v) for u,v,r,s in product(a[h],b[h],x,y)]
            low, high = min(down(z*T) for z in qs),max(up(z*T) for z in qs)
            if any(low<=z<=high for z in (-T,T)):
                break
            # Fractional linear in each coordinate. On each branch the
            # signed contrast is monotone, so both endpoints suffice.
            ys = [abs((1+q)/(1-q)).log()*T for q in (arb(low)/T,arb(high)/T)]
            ranges.append([min(map(down,ys)),max(map(up,ys))])
        d = None
        if len(ranges)==2:
            r,s = ranges
            d = max(0,r[0]-s[1],s[0]-r[1])
        results.append(dict(pair=[i+4,j+4],drift_lower=d,guaranteed=d is not None and d>4*E))
    return results


def run():
    ctx.prec = 288
    ctx.threads = 1
    laws = json.loads(lock("design274.json"))["laws"]
    rows = read_fields()
    need(len(rows)==76, "all levels")
    for i,r in enumerate(json.loads(lock("field273.json"))["rows"],4):
        p,q = rows[i][0]
        need(down(q/p*T) == r["direct"][1]["ratio_floor"], "direct prior height")
    first, second = [counts(laws, rows, k) for k in (1,2)]
    panel = [windows(k) for k in (1,2)]
    out = dict(scale=T, pure_tolerance=SLACK, contrast_error=E, arms=[first[0],second[0]],
               union=[len(a|b) for a,b in zip(first[1],second[1],strict=True)],
               intersection=len(first[1][0]&second[1][0]), windows=panel,
               window_hits=[sum(r["guaranteed"] for r in p) for p in panel],
               window_union=len({tuple(r["pair"]) for p in panel for r in p if r["guaranteed"]}))
    print({k:v for k,v in out.items() if k != "windows"})
    return out


if __name__ == "__main__":
    create = mode()
    save("score274.json", encoded(run()), create)
