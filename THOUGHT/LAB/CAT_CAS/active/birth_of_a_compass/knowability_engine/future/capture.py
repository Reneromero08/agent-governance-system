"""Capture packets once each and keep comparison and truth separate.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: anonymous calibration, fixed design and blind mixture generator.
VERIFICATION INPUTS: the public writer never receives recipes, groupings or questions.
"""
from random import Random
from fractions import Fraction as F
from ledger22 import S,E,read,save,pin,need
from writer import estimate, encode


def gen(n,rng):
    for i in range(n):
        yield "center",[(i,1)]
    for m in range(1,n+1):
        for _ in range(2):
            yield "blend",[(i,rng.randrange(1,65537)) for i in rng.sample(range(n),m)]


def receive(block,mode,parts,rng):
    den = sum(w for _,w in parts)
    delta = (S//E)*3//5
    for site in block:
        yield [round(F(sum(site[i][j]*w for i,w in parts),den))+
               (rng.choice([-delta,delta]) if mode=="blend" else 0) for j in (0,1)]


def run():
    config = read("design")
    need(config["writer"]==pin("writer.py") and config["menu"]==pin("../entropy/menu.json"),"design")
    rng = Random(220122)
    rows = []
    for p,(block,plan) in enumerate(zip(read("../entropy/menu"),config["panels"],strict=True)):
        for mode,parts in gen(plan["n"],rng):
            raw = list(receive(block,mode,parts,rng))
            rank = encode(estimate(iter(raw),plan),plan["k"])
            need(0<=rank<2**plan["bits"],"packing")
            rows.append(([p,rank],raw,[mode,parts]))
    rng.shuffle(rows)
    records,raw,truth = zip(*rows)
    save("records",dict(design=pin("design.json"),rows=records))
    save("full",raw)
    save("recipes",truth)
    print(len(records),pin("records.json"))


if __name__=="__main__":
    run()
