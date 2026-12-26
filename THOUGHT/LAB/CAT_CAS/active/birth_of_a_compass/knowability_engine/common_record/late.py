"""Fit late separators on public images of each already frozen language.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: calibration, common languages, questions. Old prefix counts only for diagnostics.
VERIFICATION INPUTS: no unknown packets or truth.
"""
from collections import Counter
from fractions import Fraction as F
from archive import HERE,read,save,pin,S,E
from encoder import G,LANG
import sys
sys.path.insert(0,str(HERE.parent/"critical"))
from challenge import check,rowpair


def rows(block,plan,name):
    out=[]
    for t,plane in enumerate(block):
        raw=rowpair(plane)
        if name=="full":
            out+=raw
            continue
        a,b=plan["axes"][name][t]
        values=[round(F(a*x+b*y,G)) for x,y in plane]
        cost=(raw[0][1]*(abs(a)+abs(b))+G-1)//G+1
        out.append((values,cost))
    return out


def run():
    summary=[]
    q=read("questions")
    for p,block in enumerate(read("../entropy/menu")):
        parts=read("../entropy/groups")["groups"][p]["parts"]
        plan=read("language")["plans"][p]
        grids={tag:rows(block,plan,tag) for tag in LANG}
        prefix={sum(1<<j for j in t["cut"]):t["prices"]["raw"]
                for t in read("../entropy/audit")["panels"][p]["tasks"]}
        scores=[]
        for m in q["cuts"]:
            a=tuple(sorted(i for j,g in enumerate(parts) if m>>j&1 for i in g))
            b=tuple(sorted(set(range(len(block[0])))-set(a)))
            record={tag:check(grid,a,b) for tag,grid in grids.items()}
            if m.bit_count()==3:
                k=prefix.get(m,prefix.get(63-m))
                record["early"]=dict(check(grids["principal"][:k],a,b),k=k)
            scores.append(record)
        summary.append(scores)
        for name in LANG+("early",):
            print(p,name,Counter(row[name]["status"] for row in scores if name in row),flush=True)
    save("late_bounds",dict(scores=summary,design=pin("language.json"),query=pin("questions.json")))


if __name__=="__main__":
    run()
