"""Price the entire decoded polygon and return a midpoint or refusal.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pick264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from flint import arb
import numpy as np
from double261 import E,SCALE,ball,bounds
from pick263 import propose,moment,DEN,UNIT
from angle264 import Family,verify,TARGET
from grade254 import load,check
from peel227 import need,encoded,digest,lock,save,mode

SRC = ("PLAN264.md","DELIVERY264.md","angle264.py","angle264.json","prices264.py",
       "pick264.py","pick263.py","sites262.py","double261.py","offer262.py",
       "jet263.py","fan262.py","cut262.py","off264.json","grade254.py","peel227.py")


def put(i,b,sign=False):
    v = i+(2**(b-1) if sign else 0)
    need(type(v)==int and 0<=v<2**b,"Wire range")
    return f"{v:0{b}b}"


def take(s):
    pos = 0
    def read(b=0,sign=False):
        nonlocal pos
        if not b:
            need(pos==len(s),"Trailing data")
            return
        pos += b
        need(pos<=len(s),"Truncated")
        return int(s[pos-b:pos],2)-(2**(b-1) if sign else 0)
    return read


def encode(design):
    ids,extra = design["ids"],design["extra"]
    time = put(len(ids),9)+"".join(put(i,14) for i in ids)
    proof = put(len(extra),4)+"".join(put(k,8) for k,w in extra)
    for row in design["rows"]+[w for k,w in extra]:
        proof += "".join("1" if t else "0" for t in row)
        proof += "".join(put(t,40,True) for t in row if t)
    return time,proof


def decode(time,proof):
    t,w = take(time),take(proof)
    ids = [t(14) for _ in range(t(9))]
    t()
    axes = [w(8) for _ in range(w(4))]
    rows = []
    for _ in range(5+len(axes)):
        mask = [w(1) for j in ids]
        rows.append([w(40,True) if b else 0 for b in mask])
    w()
    extras = [[k,r] for k,r in zip(axes,rows[5:],strict=True)]
    need(encode(dict(ids=ids,rows=rows[:5],extra=extras))==(time,proof),"Inconsistent")
    model = Family()
    note,lines = verify(model,ids,rows[:5],extras)
    need(note["upper"]+2<=TARGET,"Insufficient")
    return model.f,ids,note,lines


def pack(column):
    return "".join(put(i,63,True) for i in column)


def read_column(s,n):
    t = take(s)
    y = [t(63,True) for _ in range(n)]
    t()
    return y


def respond(f,packet,ids,upper):
    need(len(packet)==len(ids)>0,"Protocol")
    # All log differences formed before floating conversion.
    before = digest(encoded(packet))
    center = packet[0]
    data = [tick-center for tick in packet]
    rows = []
    for j in ids:
        g,phase = f.sensor(j)
        rows.append((abs(g).log(),[(phase[p]/g).real for p in f.ps]))
    Y = [(arb(t)/SCALE-(log-rows[0][0]))/ball(E)
         for t,(log,row) in zip(data,rows,strict=True)]
    M = np.array([[float(v) for v in row] for log,row in rows])
    quote = propose(Y,M)
    v,h = quote[:-1],quote[-1]
    need(len(v)==139 and max(map(abs,v))<=DEN,"Cube")
    err = max(abs(y-(h+sum(a*i for a,i in zip(row,v,strict=True)))/DEN).upper()
              for y,(_,row) in zip(Y,rows,strict=True))
    t = E*len(v)*100/99
    cap = 1+(t*t/(2*(1-t))+F(1,2*SCALE))/E
    need(err<ball(cap),"Recheck failed")
    ans = moment(f,v)
    need(all(-2**39<=i<2**39 for i in ans),"Range")
    code = "1"+"".join(f"{i+2**39:040b}" for i in ans)
    need(len(code)==81 and [int(code[j:j+40],2)-2**39 for j in (1,41)]==ans,"Codec")
    need([t+center for t in data]==packet and digest(encoded(packet))==before,"Return")
    return dict(ok=True,offset=ans,code=code,proposal=quote,bound=upper+2,
                error=bounds(err,UNIT)[1],allowed=bounds(ball(cap),UNIT)[0])


def run():
    design = load("angle264.json")
    check(design["inputs"])
    choice = design["selected"]
    time,proof = encode(choice)
    f,ids,note,lines = decode(time,proof)
    need(ids==choice["ids"] and note==choice["trace"][-1] and note["upper"]==62025141,
         "Certificate")
    t = load("off264.json")
    need(t["schedule"]==digest(encoded(ids)),"Order")
    result = []
    for column in t["packets"]:
        wire = pack(column)
        values = read_column(wire,len(ids))
        need(values==column,"Channel")
        try:
            item = respond(f,values,ids,note["upper"])
        except (ValueError,ArithmeticError) as exc:
            item = dict(ok=False,reason=str(exc),code="0"*81)
        need(pack(values)==wire and len(wire)==63*len(ids),"Restoration")
        print("Accepted",item["ok"],item.get("offset"),item.get("reason"),flush=True)
        result.append(dict(key=digest(encoded(values)),**item))
    cost = [len(time),len(proof),63*len(ids),81]
    padded = [(n+7)//8*8 for n in cost]
    return dict(rows=result,unit=UNIT,den=DEN,sites=len(ids),depth=27*len(ids),
                bits=cost[2],output=cost[3],cost=cost,padded=padded,
                first=sum(padded),repeat=sum(padded[2:]),certificate=note,
                strip_ticks=lines,schedule=digest(time.encode()),prices=digest(proof.encode()))


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("pick264.json",encoded(dict(inputs=src,**run())),write)
