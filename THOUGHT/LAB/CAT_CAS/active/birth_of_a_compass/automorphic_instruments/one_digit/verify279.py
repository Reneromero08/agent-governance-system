"""Grade sealed completions, test direct access and challenge uniqueness.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify279.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover the forced reachable space and test an unknown reflection
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: conditional interval moment analysis and exact software controls
"""
from collections import Counter
from math import prod
from statistics import median

from itertools import groupby

from infer279 import (Q, S, PREFIX, WORDS, HELD, OLD, WEIR, Path, bank, check, dot,
                      json, learn, naive, packed, pin, raw, run, save, weir)

ORIG = "a aa aaa aaaa b c ab ac bc bb cc".split()
NEW = [f"products279_{i}.json" for i in range(3)]
SEAL = "d95f2b550f5cb945cd603b22f27f873986b8d3a19cf76cf15396b8f980f467b0"


def targets(words):
    def point(w):
        z = prod(dict(a=2+1j,b=3+2j,c=4+1j)[t.lower()] if t.islower() else
                 dict(A=2-1j,B=3-2j,C=4-1j)[t] for t in w)
        return sorted([abs(int(z.real)),abs(int(z.imag))],reverse=True)
    return [point(w) for w in words]


def read():
    check(__debug__ and pin("forecast279.json")==SEAL,"sealed predictions")
    forecast = run()
    check(packed(forecast)==Path("forecast279.json").read_bytes(),"forecast replay")
    rows = bank()
    extra = {}
    for paths,words in [(OLD,ORIG),(NEW,WORDS)]:
        for j,f in enumerate(paths):
            obj = json.loads(Path(f).read_bytes())
            check(all(pin(p)==h for p,h in obj["inputs"].items()),"source pin")
            check(obj["scale"]==S and obj["targets"]==targets(words),"coordinates")
            if paths==NEW:
                check(obj["seal"]==SEAL and obj["words"]==words,"forecast")
                check([r["id"] for r in obj["rows"]]==list(range(j,76,3)),"coverage")
                for r in obj["rows"]:
                    i = r["id"]
                    check(all(r[k]==rows[i][k] for k in ("equations","seed","columns","rank")),"grid")
                    extra[i] = r
    return rows,extra,forecast["rows"]


def synthetic():
    out = []
    for count in (1,2,3):
        nodes = [(Q(i),Q(i,2),Q(1-i)) for i in range(count)]
        def truth(w):
            return sum(prod(row[int(d)] for d in w) for row in nodes)/Q(count)
        data = {}
        for k in range(7):
            for suffix in ("","1","2"):
                w = "0"*k+suffix
                data[w] = [truth(w)]*2
        m,log = learn(data,False)
        check(m.n==count and log["stop"]=="boundary","exact order")
        out.append(log["basis"])
    return out


def polynomial(w,mu,beta,hecke=True,flip='ABC'):
    # Coefficients in a centered real variable, conjugation negates it.
    p = [Q(1)]
    for t in sorted(set(w)):
        k = t.lower()
        prev = []
        slope = -beta[k] if t in flip else beta[k]
        for _ in range(w.count(t)):
            tmp = [Q(0)]*(len(p)+1)
            for j,u in enumerate(p):
                tmp[j] += mu[k]*u
                tmp[j+1] += slope*u
            if hecke:
                for j,u in enumerate(prev):
                    tmp[j] -= u
            prev,p = p,tmp
    return p


def expect(p,v,law):
    return sum(a*v**j*sum(w*t**j for w,t in law) for j,a in enumerate(p[::2]))


def rivals(mu,beta,v,boxes):
    # T takes positive values or zero. Given T, Y is equiprobable +/-sqrt(v*T).
    # Use slack only for constructing a counterexample after scoring.
    pol = {w:polynomial(w,mu,beta) for w in boxes}
    def scores(law):
        return {k:expect(p,v,law) for k,p in pol.items()}
    pair = [(Q(1),Q(1))]
    scores2 = scores(pair)
    slack = min(min(scores2[k]-lo,hi-scores2[k]) for k,(lo,hi) in boxes.items())
    check(slack>0 and all(abs(mu[k])<2 and beta[k]**2*v<(2-abs(mu[k]))**2
                          for k in mu),"strict pair required")
    eps = Q(1,2)
    while (v**2*eps**2>=slack or any(beta[k]**2*v*(1+eps)>=(2-abs(mu[k]))**2 for k in mu)):
        eps /= 2
    s = eps**2
    three = [(s/(1+s),Q(0)),(1/(1+s),1+s)]
    four = [(Q(1,2),1-eps),(Q(1,2),1+eps)]
    same = scores(three)
    check(same==scores(four) and all(lo<same[k]<hi for k,(lo,hi) in boxes.items()),"twins")
    check({w for w in boxes if scores2[w]!=same[w]}=={"aaaa","aaaA","aaAA"},"fourth")
    gap = (expect(polynomial("aaaaaa",mu,beta),v,four)
           -expect(polynomial("aaaaaa",mu,beta),v,three))
    check(gap==v**3*s*(1-s)>0,"sixth")
    discovery = []
    for law in (pair,three,four):
        def answer(word):
            w = "".join("abc"[int(k)] for k in word if k!="3")
            return expect(polynomial(w,mu,beta,False),v,law)
        res = weir.learn([],answer,"direct")
        check(res["status"]=="closed","rank test")
        discovery.append(res["words"])
    check(list(map(len,discovery))==[2,3,4],"rank test")
    return dict(epsilon=str(eps),gap6=str(gap),basis=discovery,slack=str(slack))


def split_bounds(boxes,k):
    # No two-branch closure used here. Equal conjugate marginals required.
    lo,hi = boxes[k]
    m,M = boxes[k*2]
    x,X = boxes[k+k.upper()]
    q = 0 if lo<=0<=hi else min(lo**2,hi**2)
    r = max(lo**2,hi**2)
    odd = [1+m-X,1+M-x]
    even = [1+m+x-2*r,1+M+X-2*q]
    bound = None if odd[0]<=0 else even[1]/(even[1]+odd[0])
    return dict(odd=list(map(str,odd)),even=list(map(str,even)),
                even_fraction_max=None if bound is None else float(bound))


def fixed_product(model,word):
    # Post-seal correction. Equal responses do not identify prime ideals.
    v = model.e
    for k,group in groupby(sorted(word)):
        prev = [Q(0)]*model.n
        for _ in group:
            prev,v = v,[x-y for x,y in zip(model.apply(k.lower(),v),prev,strict=True)]
    return dot(model.means,v)


def relative(boxes,bounds):
    # Twice the Gram matrix of (X_i - conjugate X_i)/2.
    out = {}
    for i,j in ("ab","ac","bc"):
        a,b = boxes[i+j]
        c,d = boxes[i+j.upper()]
        lo,hi = a-d,b-c
        gap = max(lo,-hi,Q(0))
        den = Q(bounds[i]["odd"][1])*Q(bounds[j]["odd"][1])
        check(den>0 and den>=gap**2,"Gram consistency")
        out[i+j] = dict(sign=1 if lo>0 else -1 if hi<0 else 0,
                        squared_lower=str(gap**2/den))
    return out


def verify():
    rows,extra,forecast = read()
    results = []
    for i,r in enumerate(rows):
        grade = forecast[i]
        check(grade["id"]==i,"binding")
        signals = raw(r)
        coeff = r["coeff"]+extra[i]["coeff"]
        boxes = {w:(Q(a,S),Q(b,S)) for w,(a,b) in zip(ORIG+WORDS,coeff,strict=True)}
        for d,w in [("001","aab"),("002","aac")]:
            signals[d] = [a+b for a,b in zip(boxes[w],boxes[w[-1]],strict=True)]
        diagnostic,calls = naive(signals)
        answers = grade["predictions"]
        mistakes = {}
        for label,j,src in [("sealed_free_collapsed",0,answers),("sealed_collapsed",1,answers),("exchanged",2,answers),
                            ("sham",2,forecast[(i+1)%len(rows)]["predictions"])]:
            mistakes[label] = [w for w in HELD+WORDS if not boxes[w][0]<=Q(src[w][j])<=boxes[w][1]]
        data = {w:signals[w] for w in ("",*PREFIX)}
        fixed_models = {}
        for label,sym in (("free_fixed",False),("fixed",True)):
            model,_ = learn(data,sym)
            fixed_models[label] = model
            mistakes[label] = [w for w in HELD+WORDS if not boxes[w][0]<=fixed_product(model,w)<=boxes[w][1]]
        # Independent reconstruction in the centered coordinate picked by Weir.
        basis = grade["symmetric"]["basis"]
        check(basis==["","0"] and grade["live"]["basis"]==basis,"observed pivot")
        mu = {k:sum(data[str(j)])/2 for j,k in enumerate("abc")}
        v = sum(data["00"])/2-mu["a"]**2
        beta = {k:(sum(data["0"+str(j)])/2-mu["a"]*mu[k])/v for j,k in enumerate("abc")}
        patterns = []
        for mask in range(8):
            flipped = "".join(k for j,k in enumerate("ABC") if mask & (1<<j))
            errors = []
            for w in HELD+WORDS:
                p = polynomial(w,mu,beta,flip=flipped)
                z = expect(p,v,[(Q(1),Q(1))])
                if mask==7:
                    check(z==Q(answers[w][2]),"sealed centered prediction")
                if mask==0:
                    check(z==fixed_product(fixed_models["fixed"],w),"distinct fixed factors")
                if not boxes[w][0]<=z<=boxes[w][1]:
                    errors.append(w)
            if not errors:
                patterns.append(flipped)
        bounds = {k:split_bounds(boxes,k) for k in "abc"}
        results.append(dict(id=i,direct=diagnostic,calls=calls,miss=mistakes,
                            admissible=patterns,bounds=bounds,relative=relative(boxes,bounds),
                            rivals=rivals(mu,beta,v,boxes)))
    fits = {}
    for label in results[0]["miss"]:
        fits[label] = {}
        for name,group in [("retrospective",HELD),("new",WORDS),("mixed",WORDS[2:])]:
            misses = [set(r["miss"][label]) & set(group) for r in results]
            fits[label][name] = [sum(not z for z in misses),sum(len(group)-len(z) for z in misses)]
    points = [(r["id"],k,b) for r in results for k,b in r["bounds"].items()]
    ratios = [(b["even_fraction_max"],i,k) for i,k,b in points if b["even_fraction_max"] is not None]
    angles = [(Q(b["squared_lower"]),r["id"],k) for r in results for k,b in r["relative"].items()]
    odd = json.loads(Path("joint277.json").read_bytes())["pred"]
    oriented = 0
    for d,r,w in zip(results,rows,odd,strict=True):
        check(w["seed"]==r["seed"] and w["id"]==r["id"],"odd binding")
        signs = dict(zip("abc",w["signs"][:3],strict=True))
        oriented += sum(b["sign"]==signs[i]*signs[j] for (i,j),b in d["relative"].items())
    info = dict(odd_agreement=oriented,nonzero=sum(z>0 for z,_,_ in angles),worst_squared=float(min(angles)[0]),
                worst_pair=min(angles)[1:],median_squared=float(median(x[0] for x in angles)),
                equations=sum(r["equations"] for r in extra.values()),synthetic=synthetic(),
                direct=dict(Counter(r["direct"] for r in results)),fits=fits,
                positive_odd=len(ratios),min_odd=float(min(Q(b["odd"][0]) for _,_,b in points)),
                even_includes_zero=sum(Q(b["even"][0])<=0<=Q(b["even"][1]) for _,_,b in points),
                worst=max(ratios),median=median(v[0] for v in ratios),
                only_ABC=sum(r["admissible"]==["ABC"] for r in results))
    return dict(summary=info,rows=results,
                inputs={f:pin(f) for f in ("verify279.py","forecast279.json","joint277.json",WEIR,*OLD,*NEW)})


if __name__=="__main__":
    report = verify()
    print(json.dumps(report["summary"],sort_keys=True))
    save("score279.json",report)
