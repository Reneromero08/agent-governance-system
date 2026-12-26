"""Audit both proposed instruments and structural refusals.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: frozen answers and rival directions.
VERIFICATION INPUTS: separately enumerated lattice shells, class characters, recipes and pure template responses.
"""
from fractions import Fraction as F
from math import isqrt
from flint import arb_mat as M
from scipy.linalg import qr
import numpy as np
from base27 import R,ctx,read,save,need,pin,dot,up,pack,U,EPS,S,JMAX
from source27 import grid,recipes,T
from source import matrix
from panel import raw
ctx.prec=416
SEAL="07f3c2ac07a47b6d9e22f59447617c1e6e37c6c7d8e0589862b3fb8f9e4a5916"


def rat(z):
    return R(z.numerator)/z.denominator


def decode(row):
    return [F(v,row[0]) for v in row[1:]]


def count(seq,n):
    # Independent integer enumeration includes both vectors of each
    # opposite pair. Principal units divide by another two.
    v=[raw(*f,n) for f in seq]
    return [F(v[0],4)]+[F(x,2) for x in v[1:]]


def library(p):
    d=p["d"]
    fs=grid(d)
    n=len(fs)-1
    seq=list(map(tuple,p["forms"]))
    rows=matrix(d,n)
    # E18 enumerates its own folded orbit. Re-index its result by the
    # received labels and verify the corresponding moment recurrence.
    chars=[[-row[fs.index(f)-1]/2 for f in seq[1:]] for row in rows]
    for row in chars:
        need(abs(sum(row)+R(1)/2)<R(2)**-310,"character sum")
        prev,cur=R(1),row[0]
        for value in row:
            need(abs(value-cur)<R(2)**-200,"folded ordering")
            prev,cur=cur,2*row[0]*cur-prev
    questions={}
    for name,t in p["targets"].items():
        prime=t["ticket"][0]
        need(all(prime%k for k in range(2,isqrt(prime)+1)),"prime")
        q=count(seq,prime)
        need(q[0]==0 and sum(q)==1 and q[1:]==p["tasks"][name]["q"],"ticket class")
        questions[name]=q[1:]
    for label,s in (("sum",1),("difference",-1)):
        questions[label]=[x+s*y for x,y in zip(questions["left"],questions["right"],strict=True)]
    shell=[count(seq,m) for m in range(2,p["first_split"]+1)]
    need(shell[:7]==list(map(decode,p["rows"])),"shell convention")
    moments=[[0]+[int(k==j) for j in range(n)] for k in range(n-1)]
    return questions,chars,shell,moments


def strict_pair(chars,row):
    n=len(chars)
    den,*v=row
    a=[dot(c,v)/(2*(2*n+1)*den) for c in chars]
    x,y=([R(1)/n+sign*w for w in a] for sign in (1,-1))
    need(all(w>0 for w in x+y) and all(abs(sum(u)-1)<R(2)**-300 for u in (x,y)),"simplex")
    diff=[p-q for p,q in zip(x,y,strict=True)]
    need(all(abs(dot(diff,z)-R(j)/(4*den))<R(2)**-300 for j,z in zip(v,zip(*chars),strict=True)),
         "Fourier perturbation")
    return x,y


def check_span(q,bank,claim,chars):
    depth=claim["depth"]
    rows=claim["rivals"]
    need(len(rows)==(len(bank)+1 if depth is None else depth),"missing rival")
    gaps=[]
    for k,row in enumerate(rows):
        v=decode(row)
        need(sum(v)==0 and sum(map(abs,v))==1 and all(dot(r[1:],v)==0 for r in bank[:k]),"prefix")
        gap=abs(dot(v,q))/4
        need(gap>F(2*EPS,U),"unseparated")
        strict_pair(chars,row)
        gaps.append([gap.numerator,gap.denominator])
    if depth is None:
        need(claim["formula"] is None,"refusal")
    else:
        off,*mix=decode(claim["formula"])
        need(len(mix)==len(bank) and not any(mix[depth:]),"nonprefix formula")
        delta=[dot(mix,col) for col in zip(*bank)]
        const=off+delta[0]
        need(all(x-y==2*const for x,y in zip(delta[1:],q,strict=True)),"upper certificate")
    return gaps


def encloses(b,z):
    return abs(b[0]-z*U)<b[1]


def controls(archive,templates,L,questions,truth):
    # Directly solve the dual system on the entire common prefix.
    n=len(templates["pure"][0])
    A=[[R(word[k],1)/T for word in row] for row in templates["pure"][:L] for k in (0,1)]
    Y=[[R(row[j][k],1)/S for row in archive["packets"]] for j in range(L) for k in (0,1)]
    ids=qr(np.array([[float(x.mid()) for x in r] for r in A]).T,
           mode="economic",pivoting=True)[2][:n].tolist()
    report=dict(rows=ids,template_components=2*L*n,certified=0)
    try:
        C=M([A[i] for i in ids]).transpose().solve(M(list(questions.values())).transpose(),
                                                  algorithm="precond")
    except (ValueError,ZeroDivisionError):
        return dict(report,failure="minor")
    if not all(x.is_finite() for row in C.tolist() for x in row):
        return dict(report,failure="nonfinite")
    bounds=(C.transpose()*M([Y[i] for i in ids])).tolist()
    scores={}
    for name,line in zip(questions,bounds,strict=True):
        words=list(map(pack,line))
        need(all(encloses(b,y) for b,y in zip(words,truth[name],strict=True)),"template projection")
        hits=sum(e<=EPS for v,e in words)
        scores[name]=dict(issued=hits,radius=max(e for v,e in words))
        report["certified"]+=hits
    return dict(report,scores=scores)


def pair_record(p,shells,archive,truth,tags):
    v=decode(p["tasks"]["left"]["shell"]["rivals"][-1])
    q=p["tasks"]["difference"]["q"]
    need([2*x for x in v]==q,"exchange witness")
    # Shell 1 is the common normalization.
    jumps=[dot(row[1:],v)/4 for row in shells]
    need(not any(jumps[:-1]) and jumps[-1]==F(1,8),"horizon")
    a,b=tags.index("left+"),tags.index("left-")
    u,v=(archive["packets"][j] for j in (a,b))
    gap=[max(abs(x-y) for x,y in zip(z,w,strict=True)) for z,w in zip(u,v,strict=True)]
    threshold=2*S//2**24
    idx=next((j for j,e in enumerate(gap) if e-2>threshold),None)
    need(idx is not None and all(e+2<=threshold for e in gap[:idx]),"24-bit edge")
    need(max(gap)>4,"wave separation")
    sides={k:[pack(r[a]),pack(r[b])] for k,r in truth.items()}
    need(abs(truth["left"][a]-truth["left"][b]-R(1)/8)<R(2)**-300,"left")
    need(abs(truth["right"][a]-truth["right"][b]+R(1)/8)<R(2)**-300,"right")
    need(abs(truth["sum"][a]-truth["sum"][b])<R(2)**-300,"sum")
    return dict(indices=[a,b],answers=sides,split=p["first_split"],gaps=gap,
                first24=idx,first112=next(j for j,e in enumerate(gap) if e>4))


def evaluate(p,d,w,t,c):
    field=p["d"]
    need(field==d["d"]==w["d"]==t["d"]==c["d"],"field")
    qs,chars,shells,moments=library(p)
    tags,weights=zip(*recipes(p))
    need(len(tags)==16 and all(len(a)==JMAX+1 for a in w["packets"]),"release")
    pure={name:[dot(r,list(map(rat,q))) for r in chars] for name,q in qs.items()}
    truth={name:[dot(v,z) for v in weights] for name,z in pure.items()}
    scores={}
    prefix=0
    for name,q in qs.items():
        spec=p["tasks"][name]
        need(q==spec["q"],"question")
        rec={k:check_span(q,bank,spec[k],chars) for k,bank in (("shell",shells[:7]),("moment",moments))}
        result=c["results"][name]
        actual=truth[name]
        rec["answers"]=list(map(pack,actual))
        if spec["shell"]["depth"] is None:
            need(result==dict(status="outside prefix"),"false claim")
        else:
            need(result["status"]=="issued","missing answer")
            prefix=max(prefix,d["specs"][name]["first"]["112"]["J"]+1)
            for arm in ("bounds","baseline"):
                line=result[arm]
                need(all(encloses(b,z) for b,z in zip(line,actual,strict=True)),"outside enclosure")
                rec[arm]=dict(certified=sum(e<=EPS for v,e in line),centers=sum(
                    abs(v-U*z)<=EPS for (v,e),z in zip(line,actual,strict=True)),
                    error=max(up(R(v)/U-z) for (v,e),z in zip(line,actual,strict=True)),
                    radius=max(e for v,e in line))
            need(rec["bounds"]["certified"]==16,"target")
            rec["shift_misses"]=sum(abs(v-z*U)>EPS for (v,_),z in
                                     zip(result["bounds"],actual[1:]+actual[:1],strict=True))
        scores[name]=rec
    need(sum("bounds" in s for s in scores.values())==5,"question count")
    equal=sum(abs(a-b)*U>2*EPS for a,b in zip(truth["left"],truth["right"],strict=True))
    pure_fail=sum(abs(2*x*x-1-y)*U>EPS for x,y in zip(truth["two"],truth["four"],strict=True))
    shifted=sum(v.get("shift_misses",0) for v in scores.values())
    need(equal and pure_fail and shifted,"control tie")
    pair=pair_record(p,shells,w,truth,tags)
    full=controls(w,t,prefix,pure,truth)
    print(field,prefix,full["certified"],equal,pure_fail,shifted,pair["first24"],flush=True)
    return dict(d=field,tags=tags,n=len(chars),scores=scores,pair=pair,prefix=prefix,
                templates=full,jobs=t["counts"],equal_misses=equal,pure_misses=pure_fail,shift=shifted)


if __name__=="__main__":
    need(pin("calls.json")==SEAL,"seal")
    g,d,w,t,c=map(read,("geometry","design","waves","templates","calls"))
    need(c["waves"]==pin("waves.json")==t["data"] and t["unit"]==T and w["unit"]==S
         and c["design"]==w["design"]==pin("design.json") and d["geometry"]==pin("geometry.json")
         and c["program"]==pin("reader27.py") and w["source"]==pin("source27.py"),"bindings")
    panels=[evaluate(*row) for row in zip(*(z["panels"] for z in (g,d,w,t,c)),strict=True)]
    need(len(panels)==2,"second field")
    save("scores",dict(panels=panels,unit=U,epsilon=EPS,calls=SEAL,templates=pin("templates.json")))
