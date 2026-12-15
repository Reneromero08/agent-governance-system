"""Decode and certify the selected midpoint reader from its complete finite message.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh wire262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from flint import arb
from cut262 import bound,TARGET
from sites262 import Frame,lower
from double261 import SCALE,N,E,ball,bounds,cache
from offer262 import D,C
from fan262 import UNIT
from grade254 import load,check
from peel227 import need,digest,encoded,save,lock,mode

SRC = ("wire262.py","CUT262.md","cut262.json","cut262.py","sites262.py",
       "rays262.json","fan262.py","double261.py","offer262.py","grade254.py")


def field(n,w):
    need(0<=n<1<<w,"Field overflow")
    return f"{n:0{w}b}"


def encode(plan,quotes):
    s,ids = plan["summary"],plan["schedule"]
    ranks = {t:k for k,t in enumerate(ids)}
    mask = s["mask"]
    parts = [field(mask,8),field(len(ids),10)]
    parts.extend(field(t,14) for t in ids)
    for k in s["axes"]:
        for t,n in quotes[k]["dual"]:
            parts.extend([field(ranks[t],10),field(n+2**33,34)])
    header = sum(map(len,parts))
    with cache().open("rb") as tape:
        for t in ids:
            tape.seek(8*t)
            raw = tape.read(8)
            need(len(raw)==8,"Reading")
            parts.append(field(int.from_bytes(raw,"little",signed=True)+2**62,63))
    word = "".join(parts)
    payload = int(word+"0"*((-len(word))%8),2).to_bytes((len(word)+7)//8,"big")
    return payload,dict(count=len(ids),units=27*len(ids),header=header,mask_count=18,
                        schedule=14*len(ids),signed=44*139*len(s["axes"]),
                        readings=len(word)-header,padding=(-len(word))%8,
                        stored=8*len(payload),sha256=digest(payload))


def decode(payload):
    word = "".join(field(i,8) for i in payload)
    pos = 0
    def take(width):
        nonlocal pos
        pos += width
        need(pos<=len(word),"Truncated message")
        return int(word[pos-width:pos],2)
    mask,size = take(8),take(10)
    need(mask.bit_count()>=2 and 0<size<N,"Header")
    ids = [take(14) for _ in range(size)]
    need(sorted(set(ids))==ids and max(ids)<N,"Sites")
    prices = {}
    for k in range(10):
        if k<8 and not mask>>k&1:
            continue
        pairs = []
        for _ in range(139):
            rank = take(10)
            need(rank<size,"Unpurchased time")
            pairs.append((ids[rank],take(34)-2**33))
        prices[k] = pairs
    readings = {i:take(63)-2**62 for i in ids}
    need(word[pos:]=="0"*((-pos)%8),"Padding")
    need(set(readings)=={j for q in prices.values() for j,n in q},"Unbound row")
    return mask,prices,readings


def receive(payload):
    # The schedule, every dual coefficient and every reading used in
    # this certificate must be recoverable from the byte string alone.
    mask,prices,readings = decode(payload)
    f = Frame()
    rows = {}
    for j,tick in readings.items():
        g,phi = f.sensor(j)
        need(abs(abs(g).log()-arb(tick-SCALE)/SCALE)<=arb(1)/(2*SCALE),"Baseline gate")
        rows[j] = [(phi[p]/g).real for p in f.ps]
    tau = 139*E*100/99
    need(tau<1,"Expansion")
    mult = 1+(F(1,2*SCALE)+tau*tau/(2*(1-tau)))/E
    widths = [None]*10
    for k,terms in prices.items():
        residual = f.price(k)
        mass = 0
        for j,n in terms:
            w = arb(n)/D
            residual = [a-w*b for a,b in zip(residual,rows[j],strict=True)]
            mass += abs(n)
        cost = (ball(mult*F(mass,D))+sum(map(abs,residual)))*C*ball(E)
        widths[k] = bounds(cost,UNIT)[1]
    result = bound(f,widths,mask)
    need(result["upper"]<=TARGET,"Price not achieved")
    return result,widths


def run():
    plan = load("cut262.json")
    check(plan["inputs"])
    quotes = load("rays262.json")["quotes"]
    payload,bill = encode(plan,quotes)
    observed,widths = receive(payload)
    mask,prices,readings = decode(payload)
    need(list(readings)==plan["schedule"] and mask==plan["summary"]["mask"] and
         observed==plan["price"] and list(prices)==plan["summary"]["axes"] and
         all(list(map(list,terms))==quotes[k]["dual"] for k,terms in prices.items()),"Replay")
    need(bill["readings"]==len(readings)*63 and bill["stored"]==sum(bill[k] for k in
         ("mask_count","schedule","signed","readings","padding")),"Accounting")
    # Negative controls. A new reading need not satisfy this
    # deliberately narrow certificate for the baseline transcript.
    broken = bytearray(payload)
    i = bill["header"]+7
    broken[i//8] ^= 1<<(7-i%8)
    failures = []
    for bad in (payload[:-1],bytes(broken)):
        try:
            receive(bad)
        except ValueError as exc:
            failures.append(str(exc))
    need(failures==["Truncated message","Baseline gate"],"Uncaught control")
    witness = lower(readings)
    need(witness<=observed["upper"],"Impossible bracket")
    print("Selected proof",bill,observed,witness,flush=True)
    return dict(bill=bill,wire_hex=payload.hex(),widths=widths,certificate=observed,
                witness=witness,unit=UNIT,negative=failures)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("wire262.json",encoded(dict(inputs=src,**run())),write)
