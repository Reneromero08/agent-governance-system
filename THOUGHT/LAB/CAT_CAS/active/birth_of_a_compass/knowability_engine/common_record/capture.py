"""One stream per packet, before any field mask or new contrast is supplied.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: common encoders, numeric columns, support census.
VERIFICATION INPUTS: no question file, question coefficients, tests or decoder.
"""
from random import Random
from fractions import Fraction as F
from archive import read,pin,save,need,S,E
from encoder import encode


def source(block,parts,rng):
    for i in range(len(block[0])):
        yield "atom",[(i,1)]
    for m in range(1,1<<len(parts)):
        yield "blend",[(i,rng.randrange(1,65537)) for j,g in enumerate(parts)
                       if m>>j&1 for i in g]


def samples(block,recipe,rng):
    den=sum(v for _,v in recipe)
    amp=(S//E)*3//5
    for site in block:
        yield [round(F(sum(w*site[i][k] for i,w in recipe),den))+rng.choice((-amp,amp))
               for k in (0,1)]


def run():
    config=read("language")
    need(config["source"]==pin("encoder.py"),"source")
    rng=Random(2100101)
    packets=[]
    for p,block in enumerate(read("../entropy/menu")):
        groups=read("../entropy/groups")["groups"][p]["parts"]
        for name,recipe in source(block,groups,rng):
            data=encode(config["plans"][p],samples(block,recipe,rng))
            packets.append(([p,data],[name,recipe]))
    rng.shuffle(packets)
    records,truth=zip(*packets)
    save("recordings",records)
    save("hidden",truth)
    print(len(records),"records",pin("recordings.json"))


if __name__=="__main__":
    run()
