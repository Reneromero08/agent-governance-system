"""Exact bounds for question-independent coordinates and a missing singleton.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction as F
from archive import read,pin,save,S,E,need
from encoder import Q,T


def enclose(block,groups,coeffs):
    tags=[next(j for j,g in enumerate(groups) if i in g) for i in range(len(block[0]))]
    cols=[[S]+[v for site in block for v in site[i]] for i in range(len(tags))]
    errors=[0]
    for site in block:
        peak=max([S]+[abs(x)+abs(y)+2 for x,y in site])
        errors.extend([1+(peak+E-1)//E]*2)
    raw=[]
    for j,w in enumerate(coeffs):
        def target(g):
            if g==5 and len(coeffs)==4:
                return F(1,5)
            return F(int(g==j))
        fit=max(abs(F(sum(a*b for a,b in zip(col,w,strict=True)),Q*S)-target(g))
                for col,g in zip(cols,tags))
        cost=F(sum(abs(a)*b for a,b in zip(w,errors,strict=True)),S*Q)
        raw.append(fit+cost+F(1,2*T))
    # A final barycentric coordinate absorbs the sum of all roundoffs.
    need(max(raw)<F(1,2),"signed register range")
    return raw


def run():
    out=[]
    for p,design in enumerate(read("language")["plans"]):
        block=read("../entropy/menu")[p]
        parts=read("../entropy/groups")["groups"][p]["parts"]
        four=enclose(block,parts,design["four"])
        five=enclose(block,parts,design["five"])
        b=max(four)
        # First four barycentric entries are within b, fifth within 4b.
        # A single atom per exterior field gives a matrix close to I_5.
        # Express one inner atom by a strictly positive outer mixture.
        drift=8*b/(1-20*b) if 20*b<1 else F(1)
        result=dict(four=list(map(str,four)),five=list(map(str,five)),
                    missing_weight_floor=str(F(1,5)-drift),collision=drift<F(1,5),
                    thirty=2*sum(four)<F(1,10),all_faces=sum(five)<F(1,2),
                    linear_bound=str(2*sum(five)),linear=2*sum(five)<F(1,8192))
        print(p,float(2*sum(five)),float(F(1,5)-drift),result["thirty"],result["linear"])
        out.append(result)
    save("enclosures",dict(bounds=out,design=pin("language.json")))


if __name__=="__main__":
    run()
