"""Verify the chain, compare claims and total the separately priced observations.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous equality data, one aligned slice, local gate calibration and tiny labelled comparisons
VERIFICATION INPUTS: sealed wiring, concealed translations, original tables, absolute words and one output substitution
CARRIER: catalytic_tape
REPRO: python -B run75.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a reference frame and lift a reduced distance certificate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic transducers, supplied construction language and a reversible weight register
"""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent


def packets():
    hs = []
    data = []
    for name in ("rule75","plans75","scores75"):
        blob = (HERE/(name+".holo")).read_bytes()
        value = json.loads(blob)["geometry"]["coordinates"]
        if hs:
            assert value["parent"]==hs[-1]
        hs.append(sha256(blob).hexdigest())
        assert hs[-1]==(HERE/(name+".sha256")).read_text().strip()
        data.append(value)
    for f,h in data[0]["inputs"]["here"].items():
        assert sha256((HERE/f).read_bytes()).hexdigest()==h
    return data


def main():
    fit,plans,scores = packets()
    print(fit["fit"],plans["charges"])
    counts = {k:Counter() for k in ("unit","mixed","scale","blind")}
    rivals = Counter()
    for a,b in zip(plans["rows"],scores["rows"],strict=True):
        p,e,n,tie,kind,_ = a["key"]
        q = p**e
        assert b["full"]==q*a["aligned"] and a["paid"]==q+a["aligned"]-1
        assert a["blocks"]==a["twin"]
        s = counts[kind]
        t = b["plans"][0]
        costs = dict(full=b["full"],turn=a["paid"],slice=a["aligned"],local=t["local"],cal=2*q)
        s.update(cases=1,solved=int(t["ok"]),fixed=int(t["fixed"]==3),
                 lost=int(not t["ok"] and t["fixed"]==3),ties=int(tie),
                 both=int(tie and all(v["ok"] for v in b["plans"])),
                 absolute=t.get("words",0),represented=b["words"],**costs)
        for j,name in enumerate(fit["fit"]["names"][:-1]):
            rivals[name] += int(b["rivals"][j])
        if tie:
            u = b["plans"][1]
            s.update(alt_slice=a["aligned"],alt_local=u["local"],alt_words=u.get("words",0))
        if kind=="scale" and n==384:
            print("largest",q,costs,"k",t["k"],"worlds",b["words"])
    for k,v in counts.items():
        print(k,dict(v))
    print("rivals",rivals)


if __name__=="__main__":
    main()
