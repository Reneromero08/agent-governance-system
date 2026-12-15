"""Deliver the two-coordinate answer from only the wire and observed columns.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pick266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from joint266 import grade,kernel,Family,read,TARGET
from pick264 import pack,read_column,respond
from grade254 import load
from peel227 import save,mode,need,digest,encoded,lock

SRC = tuple("""
pick266.py off266.json joint266.py codec265.py pick264.py prices264.py
angle264.py pick263.py grade254.py peel227.py
""".split())


def decide(t):
    need(set(t)=={"instrument","columns"} and set(t["instrument"])=={"time","proof"},
         "Unexpected side data")
    m = Family()
    p = t["instrument"]
    cert = grade(m,kernel(m.f),**p)
    ids = read(m,p["time"],p["proof"])[0]
    summary = cert["summary"]
    price = summary["joint"]
    need(price+2<=TARGET,"Uncertified instrument")
    rows = []
    for col in t["columns"]:
        wire = pack(col)
        values = read_column(wire,len(ids))
        try:
            r = respond(m.f,values,ids,price)
        except (ValueError,ArithmeticError) as exc:
            r = dict(ok=False,reason=str(exc),code="0"*81)
        need(wire==pack(values) and len(wire)==63*len(ids),"Measurements changed")
        rows.append(dict(key=digest(encoded(values)),**r))
    print("Reply",[(r["ok"],r.get("reason","")) for r in rows],flush=True)
    return dict(certificate=cert,ids=ids,answers=rows,bits=summary["first"]+
                (len(rows)-1)*summary["repeat"],visits=len(rows)*len(ids))


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("pick266.json",encoded(dict(inputs=src,**decide(load("off266.json")))),write)
