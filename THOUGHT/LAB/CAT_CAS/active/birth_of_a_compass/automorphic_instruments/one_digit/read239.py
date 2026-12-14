"""Enumerate possible rank records and check actual messages separately.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh read239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from itertools import combinations,product
from hashlib import sha256
from flint import ctx

from ask238 import prefix_only
from bound235 import pins,load
from colour238 import ranks,maps,CODE
from pilot238 import compact
from predict238 import components,decode,mask,P,shared
from review238 import supports,band
from peel227 import need,digest,HERE,save
from wave239 import args,PLAN,packet,triples,PAID

SRC = (PLAN,"read239.py","wave239.py","pilot238.py","panel234.py","bound235.json",
       "bound236.json","bound235.py","colour238.py","predict238.py","ask238.py",
       "common236.py","review238.py","read235.py","read236.py","witness236.py")
RUNS = {"nominal":(False,False),"mirror":(False,True),
        "stress":(True,False),"both":(True,True)}


def byrank(base,i):
    x,y = [ranks([sum(b) for b in col]) for col in base[1:]]
    return P.index(tuple(y.index(P[i][k]) for k in x))


def parity(i):
    a,b,c = P[i]
    return ((a>b)+(b>c)+(a>c))%2


def truth(seed,tag,base,paid):
    # The source has the association before erasure. Recover its message
    # from rank orders and the permutation seed, after support enumeration.
    def origin(col):
        prefix = bytes.fromhex(seed)+(tag+"."+col).encode()
        return sorted(range(3),key=lambda i:sha256(prefix+i.to_bytes(4,"big")).digest())
    y,x,a = map(origin,("y","x","a"))
    order = [y[t] for t in ranks([sum(b) for b in base[2]])]
    message = []
    for j,z in paid:
        u = origin("z"+str(j))
        zorder = [u[t] for t in ranks(z)]
        message.append(P.index(tuple(zorder.index(t) for t in order)))
    i,h = [P.index(tuple(c.index(t) for t in x)) for c in (y,a)]
    return i,h,tuple(message)


def rivals(links):
    for i,j in combinations(links,2):
        for u,v in product(links[i],links[j]):
            yield tuple(sorted((u,v)))


def study(base,paid,opts):
    worlds = list(components(base,paid,opts))
    maskpair = mask(k for k,r in worlds)
    # Cross-check every component by eliminating y, without enumerating vertices.
    other = supports(base,paid,opts)
    need(set(worlds)=={(k,r) for k,rows in other.items() for r in rows},"Support mismatch")
    links = maps(base,paid,worlds,opts)
    direct = {i:byrank(base,i) for i in links}
    record = dict(direction=decode(maskpair,"sign"),paths=len(worlds),
                  links=[[direct[i],sorted(v)] for i,v in sorted(links.items())])
    if len(links)>1:
        record.update(shared=shared(worlds,"link") is not None)
    return worlds,links,record


def score(seed,tag,base,paid,opts,flip):
    worlds,links,result = study(base,paid,opts)
    i,h,u = truth(seed,tag,base,paid)
    sign = -1 if flip else 1
    required = [(paid[j][0],sorted(paid[j][1])) for j in range(2)]
    order = ranks([sum(b) for b in base[2]])
    def agrees(rows):
        for t,(_,w) in enumerate(rows):
            for j,(k,obs) in enumerate(required):
                if w[j]!=band(opts[k],obs[P[u[j]][order.index(P[i][t])]]):
                    return False
        return True
    need(any(k==(sign,i,h) and agrees(r) for k,r in worlds),"Lost actual assignment")
    need(u in links[i] and result["direction"] in (sign,0),"Decision or rank mismatch")
    result.update(sent=u,target=byrank(base,i))
    return result


def cases(group,lifts):
    seed = digest((HERE/PLAN).read_bytes())
    readers,opts = load("bound235.json")["readers"],load("bound236.json")["options"]
    for i,t in enumerate(triples()):
        tag = group+str(i)
        row = packet([lifts[j] for j in t],seed,tag)
        yield [(key,flip,*prefix_only(row,readers,opts,PAID,stress,flip))
               for key,(stress,flip) in RUNS.items()],tag,seed,opts


def run(group,write):
    ctx.prec,ctx.threads = 192,1
    source = group+"_wave239.json"
    data = {k:[] for k in RUNS}
    for rows,tag,seed,opts in cases(group,load(source)["lifts"]):
        for k,flip,b,p in rows:
            data[k].append(score(seed,tag,b,p,opts,flip))
    for k,rows in data.items():
        multi = [r for r in rows if len(r["links"])>1]
        edges = {e for r in multi for e in rivals(dict(r["links"]))}
        print(group,k,len(rows),len(multi),"edges",len(edges),
              "loops",sum(u==v for u,v in edges),
              "conflicts",sum(CODE[u[0]]==CODE[v[0]] for u,v in edges))
    save(group+"_read239.json",compact(dict(inputs=pins(*SRC,source),cases=data)),write)


if __name__=="__main__":
    a = args()
    run(a.group,a.write)
