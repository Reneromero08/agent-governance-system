"""Route a frozen pilot to a higher real part if one extra bit does not suffice.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh route255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from math import sqrt
from pathlib import Path
import json

from observer255 import rows,N,P,U
from spacing255 import R
from peel227 import need,digest,encoded,lock,mode,save

EXTRAS = (0,1,2,3)


def route(b,extra=3):
    if b is None or (b>1 and b+extra>11):
        return None
    return (5,b+extra) if b>1 else (4,b)


def cooler():
    # Multiplying by sqrt(r) compensates for the real part rising by
    # one. Bias shifts are the constants in the moment identities.
    old,offsets = rows(P,"selected")
    def quant(w,r):
        z = [round(sqrt(r)*t) for t in w]
        z[0] = -sum(z[1:])
        return tuple(z)
    return tuple(quant(w,r) for w,r in zip(old,R,strict=True)),offsets


def issue():
    # This acquisition policy consumes only the anonymous price rows.
    prices = json.loads(lock("prices255.json"))["rows"]
    tickets = [dict(tape=w["tape"],routes={str(e):route(w["margin"],e) for e in EXTRAS})
               for w in prices if w["method"]=="selected"]
    need(len(tickets)==380 and 2**3>max(map(sqrt,R)),"Coverage")
    return dict(tickets=tickets,decoder=digest(encoded(cooler())))


if __name__=="__main__":
    write = mode()
    pins = {k:digest(lock(k)) for k in ("prices255.json","selector255.py","observer255.py")}
    pins["route255.py"] = digest(Path(__file__).read_bytes())
    data = issue()
    print(Counter(t["routes"]["3"] for t in data["tickets"][::5]))
    save("tickets255.json",encoded(dict(inputs=pins,**data)),write)
