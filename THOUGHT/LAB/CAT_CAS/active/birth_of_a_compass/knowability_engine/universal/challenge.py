"""Give identical legal answers to incompatible mixtures at both rival sites.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: sealed public class and walk intervals and rival vectors.
VERIFICATION INPUTS: common replies are checked directly against both interval centers.
"""
from core import ATOM, E, S, U, F, load, emit, pin, dot, combinations, channels, require
from random import Random


def packets(table,plan):
    A = channels(table)
    cases = []
    for n in (1,3):
        for c in combinations(ATOM,n):
            cases.append(("pure" if n==1 else "uniform", [F(int(i in c),n) for i in ATOM]))
    for key,rule in plan["pairs"].items():
        for t,box in enumerate(rule["boxes"]):
            for sign in (1,-1):
                x = [max(F(0),sign*F(v)) for v in box["delta"]]
                cases.append((key+"-"+str(t),x))
    Random(1717).shuffle(cases)
    packets,truth = [],[]
    for name,x in cases:
        require(sum(x)==1 and sum(v>0 for v in x)<=3 and min(x)>=0,"model")
        a = [dot(row,x) for row in A]
        words = [F(round(v*U),U) for v in a]
        # Rounding both coordinates and the whole calibration box fits in
        # the smallest legal complex disk, even when the true norm is tiny.
        require(all(2*(abs(v-w)+F(1,S))<F(1,E) for v,w in zip(a,words)), "disk")
        packets.append(list(zip(words[::2],words[1::2])))
        truth.append(dict(kind=name,mass=x))
    return packets,truth


if __name__ == "__main__":
    bank,rule = load("dictionary"),load("policy")
    observed,truth = dict(policy=pin("policy")),{}
    for domain in ("gas","cycle"):
        observed[domain],truth[domain] = packets(bank[domain],rule[domain])
    emit("observed",observed)
    truth["observed"] = pin("observed")
    emit("truth",truth)
