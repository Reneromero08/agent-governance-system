"""Read the ranked payload and answer new questions, without calibration rows.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from math import comb
from hashlib import sha256
import numpy as np
from ledger22 import read, pin, save, need


def unpack(code,n,k):
    need(0<=code<comb(n-1+k,n-1),"rank")
    bars = [0]*(n-1)
    hi = k+n-1
    for j in range(n-1,0,-1):
        lo = j-1
        while hi>lo+1:
            mid = (lo+hi)//2
            if comb(mid,j)<=code:
                lo = mid
            else:
                hi = mid
        bars[j-1] = hi = lo
        code -= comb(lo,j)
    need(code==0,"combinadic remainder")
    return [b-a-1 for a,b in zip([-1]+bars,bars+[k+n-1],strict=True)]


def menus(panel):
    fields = panel["field"]
    return dict(field=np.array([[int(j==v) for v in fields] for j in sorted(set(fields))],object),
                blind=np.array(panel["blind"],object),
                prime=np.array(panel["prime"],object),
                sign=np.array([[int((x>0)-(x<0)==j) for x in row]
                               for row in panel["prime"] for j in (-1,0,1)],object))


def digest(values):
    return sha256(",".join(map(str,values)).encode()).hexdigest()


def run():
    q = read("queries")
    need(q["origin"]==pin("records.json"),"wrong release")
    design = read("design")
    records = read("records")
    need(records["design"]==pin("design.json"),"metadata")
    tables = list(map(menus,q["panels"]))
    answers = []
    for p,index in records["rows"]:
        plan = design["panels"][p]
        weights = unpack(index,plan["n"],plan["k"])
        # All numerators are exact, with denominators k or k times scale.
        answers.append(dict(weights=weights, hashes={key:digest(mat@weights)
                       for key,mat in tables[p].items()}))
    save("answers",dict(queries=pin("queries.json"),answers=answers))
    print(len(answers),pin("answers.json"))


if __name__=="__main__":
    run()
