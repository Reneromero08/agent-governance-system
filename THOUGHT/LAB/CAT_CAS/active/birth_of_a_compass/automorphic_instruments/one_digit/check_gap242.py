"""Check cost certificates with integer comparisons on the frozen mode vectors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh gap242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 bound the scalar cost of recovering all probe 7 islands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from functools import lru_cache
from math import isqrt,sqrt

from partial242 import ORDER, WIDTH, FIRST, template, envelope, EPS, NOISE
from peel227 import need

# Samples are in 1e-5 units. A correction unit is one millionth of one
# packed tick. The relative residual bound is exactly 1/625.
UNIT = 10**6
TICKS = 2*10**7


def dot(a,b):
    return sum(i*j for i,j in zip(a,b,strict=True))


def nearest(n,d):
    k,r = divmod(n,d)
    return k+int(2*r>d or (2*r==d and k%2))


def overroot(p,q):
    """Upper bound for sqrt(p/q), scaled by 2^120."""
    return isqrt((p<<240)//q)+1


class Row:
    def __init__(self,seed,q):
        self.seed,self.q = seed,tuple(q)
        # Binary64 template coefficients are fixed inputs. Clear denominators.
        terms = [v.as_integer_ratio() for v in template(seed)]
        self.den = max(d for _,d in terms)
        self.b = tuple(n*(self.den//d) for n,d in terms)
        self.norm = dot(self.b,self.b)
        self.scale = TICKS*self.den
        self.x = self.realize(self.q,(0,)*4)

    def project(self,q):
        return 1000*nearest(self.scale*dot(q,self.b),1000*self.norm)

    def realize(self,q,correction):
        need(len(q)==len(correction)==4 and all(type(z) is int for z in (*q,*correction)),
             "Expected four integer readings and four integer corrections")
        need(all(2*abs(z)<UNIT for z in correction), "Quantization cell escaped")
        clean = [UNIT*x+y for x,y in zip(q,correction)]
        p = dot(clean,self.b)
        power = self.norm*dot(clean,clean)
        need(p>0 and 625**2*(power-p*p)<=power, "Outside residual cone")
        x = self.project(q)
        need(WIDTH<2*x<=8*10**12, "Outside positive archive branch")
        need(envelope(self.seed,[q[k] for k in ORDER])==(x,x), "Projection rounding drift")
        cap = 2*(EPS*sqrt(dot(q,q))/100000+NOISE)*self.den/sqrt(self.norm)+.5e-9
        need(cap<.006,"Exceeds the original wave allowance")
        return x

    @lru_cache(None)
    def bound(self,depth):
        """Independent outward enclosure for every completion of the prefix."""
        if depth==0:
            return 0,4*10**12
        if depth==4:
            return self.x,self.x
        need(1<=depth<4, "Invalid depth")
        seen = ORDER[:depth]
        s = sum(self.b[i]**2 for i in seen)
        u = self.norm-s
        p = self.scale*sum(self.q[i]*self.b[i] for i in seen)
        # |z-z_seen| <= a*z+b for z in trillionths before final rounding.
        h = 624*(1<<120)
        a = overroot(u,s)
        b = 626*self.scale*overroot(u,s*self.norm)
        need(a<h and p*h>s*b, "Unusable projection")
        lo = (p*h-s*b)//(s*(h+a))
        hi = -(-(p*h+s*b)//(s*(h-a)))
        return lo-500,hi+500


def read_rows(archive):
    rows = []
    for i in range(archive.n):
        q = [0]*4
        for k,j in enumerate(ORDER):
            seed,q[j] = archive.read(i,k)
        rows.append(Row(seed,q))
    return rows


def components(bounds,possible):
    """Build a grading partition from the two interval pair tests."""
    earlier = []
    parts = [frozenset([i]) for i in range(len(bounds))]
    for k,(a,b) in enumerate(bounds):
        parents = set()
        for j,(c,d) in enumerate(bounds[:k]):
            far = max(a-d,c-b) if possible else max(b-c,d-a)
            if far<=WIDTH:
                if k>=FIRST:
                    for i in parents & earlier[j]:
                        if parts[i]!=parts[k] or parts[j]!=parts[k]:
                            group = parts[i]|parts[j]|parts[k]
                            for m in group:
                                parts[m] = group
                parents.add(j)
        earlier.append(parents)
    return parts


def exact(xs):
    """Scalar oracle separate from the interval and live readers."""
    ids = sorted(range(len(xs)),key=xs.__getitem__)
    parts = [frozenset([i]) for i in range(len(xs))]
    for p,i in enumerate(ids):
        for r in range(p+2,len(ids)):
            k = ids[r]
            if xs[k]-xs[i]>WIDTH:
                break
            for j in ids[p+1:r]:
                if max(i,j,k)>=FIRST:
                    joint = parts[i]|parts[j]|parts[k]
                    for u in joint:
                        parts[u] = joint
    return parts


def check_upper(rows,tours,stream):
    @lru_cache(None)
    def bounds(depths):
        intervals = [rows[i].bound(d) for i,d in enumerate(depths)]
        return components(intervals,False),components(intervals,True)

    answers = 0
    for tour in tours:
        for depths,members in tour:
            lo,hi = bounds(depths)
            root = members[0]
            need(lo[root]==hi[root]==set(members), "Uncertified returned group")
            answers += 1
    for depths,current in stream:
        lo,hi = bounds(depths)
        need(lo==hi==current, "Uncertified online partition")
    return dict(answers=answers,prefixes=len(stream),states=bounds.cache_info().misses)


def variants(row,examples):
    out = {}
    for mask,q,delta in examples:
        need(1<=mask<16 and mask not in out,"Duplicate or invalid mask")
        need(all(x==row.q[i] for i,x in enumerate(q) if mask&(1<<i)),
             "Counterexample changed a read value")
        out[mask] = row.realize(q,delta)
    return out


def layouts(cost):
    # Each row must already have at least one observation.
    for a in range(1,16):
        for b in range(1,16):
            if a.bit_count()+b.bit_count()==cost-1:
                yield a,b


def check_lower(rows,proof):
    xs = [r.x for r in rows]
    n = len(xs)
    truth = exact(xs)
    need(len(proof["unseen"])==n,"Missing unseen-row case")
    for i,q in enumerate(proof["unseen"]):
        changed = xs.copy()
        changed[i] = rows[i].realize(q,[0]*4)
        need(exact(changed)!=truth,"Unseen row did not change the answer")

    # No solver schedule or particular site order enters this check.
    used = set()
    bound = n
    result = {}
    cases = 0
    for arm in ("final","extra"):
        for entry in proof[arm]:
            i,j = entry["ids"]
            step,cost = entry["at"],entry["need"]
            need(0<=i<j<step<=n and 3<=cost<=8, "Invalid pair")
            need(arm=="extra" or step==n, "Early example in final bound")
            need(not used.intersection([i,j]), "Double charge")
            used.update([i,j])
            left = variants(rows[i],entry["left"])
            right = variants(rows[j],entry["right"])
            base = exact(xs[:step])
            for a,b in layouts(cost):
                changed = xs[:step]
                changed[i],changed[j] = left[a],right[b]
                need(exact(changed)!=base, "No change in required partition")
                cases += 1
            bound += cost-2
        result[arm] = dict(lower_bound=bound,cumulative_mask_cases=cases)
    return result
