"""Extract small integer witnesses forcing six symbols from each recorder.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh witness240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from itertools import combinations
from bound235 import pins,load
from forecast240 import T,ARMS,OPTIONS
from inspect240 import columns
from match240 import sets
from pairs239 import raw
from read239 import P
from common236 import overlap
from witness236 import vertices
from peel227 import need,mode,save,encoded

SRC = ("witness240.py","gas240.json","match240.json","match240.py","witness236.py",
       "low_wave239.json","high_wave239.json","bound235.json","bound236.json",
       "pairs239.py","inspect240.py","common236.py","forecast240.py")
# Hold b fixed for each of the first five histories, a for the last one.
SPECS = ((3558,(0,1,2,3),0),(4983,(0,1,2,4),0),(23862,(2,3,4,5),0),
         (24711,(1,3,4,5),0),(28763,(0,5),2),(208,0,(0,1,2,3,4,5)))


def example(table,a,b):
    i = tuple(P[b].index(j) for j in P[a])
    for m,q in enumerate(P):
        obs = []
        for r,s in enumerate(i):
            x = overlap(table[0][r],table[2][q[r]])
            y = overlap(table[1][s],table[3][q[r]])
            strips = tuple(col[P[a][r]] for col in table[4:])
            pts = vertices((x,y),strips)
            if not pts:
                break
            u,v = [round(T*sum(col)/len(pts)) for col in zip(*pts)]
            need(x[0]<=u<=x[1] and y[0]<=v<=y[1] and
                 all(l<=c*u+T*v<=h for c,l,h in strips),"Interior point")
            obs.append((u,v))
        if len(obs)==3:
            return a,b,P.index(i),m,obs
    raise ValueError("Missing witness")


def generate():
    triples = list(sets("mix"))
    rows = raw()+load("gas240.json")["lifts"]
    menu = ARMS["original"]
    block = load("match240.json")["records"]["mix"]["ambiguous"]
    result = []
    for k,u,v in SPECS:
        t = triples[k]
        ax,ay,x,y,bands = columns([rows[i] for i in t],menu,False)
        table = [sorted(x,key=sum),sorted(y,key=sum),ax,ay,
                 *[sorted(col) for col in zip(*bands)]]
        witnesses = [example(table,i,j) for i,j in ([(a,v) for a in u] if isinstance(u,tuple)
                                                    else [(u,b) for b in v])]
        for a,b,p,h,w in witnesses:
            need([b,b] in dict(block[str(k)]["links"])[p],"Sealed ranks")
        need(len(witnesses)==len({w[2] for w in witnesses}),"Repeated target")
        centers = [[(l+h)//(2*T) for c,l,h in col] for col in table[4:]]
        result.append(dict(case=k,triple=t,columns=table[:4]+centers,rows=witnesses))
    need(len({p for k,x,y in SPECS[:-1] for p in combinations(x,2)})==15,"Clique")
    return result


def definitions(data):
    def triple(v):
        def lit(t):
            if isinstance(t,(list,tuple)):
                return "("+",".join(map(str,t))+")"
            return "("+str(t)+")" if t<0 else str(t)
        return "(at3 "+" ".join(map(lit,v))+")"
    def frame(r):
        return "mkF "+"\n      ".join(map(triple,r["columns"]))
    def rows(r):
        return "["+",\n     ".join(f"mkW {a} {b} {p} {m} {triple(pts)}"
                                  for a,b,p,m,pts in r["rows"])+"]"
    def spec(r):
        return "  -- Mixed triple "+str(r["case"])+"\n  ("+frame(r)+",\n    "+rows(r)+")"
    c,d = [OPTIONS[j] for j in ARMS["original"]]
    return (f"def c : Int := {c['c']}\ndef d : Int := {d['c']}\n"
            f"def e : Int := {c['cap']}\ndef f : Int := {d['cap']}\n"
            "def cases : List (FData "+chr(215)+" List W) := [\n"+
            ",\n".join(map(spec,data))+"\n]")


if __name__=="__main__":
    write = mode()
    data = generate()
    print("Mixed histories",len(data),"explicit links",sum(len(r["rows"]) for r in data))
    save("witness240.json",encoded(dict(inputs=pins(*SRC),cases=data)),write)
