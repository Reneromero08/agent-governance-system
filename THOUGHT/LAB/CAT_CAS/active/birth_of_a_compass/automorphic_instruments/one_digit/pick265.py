"""Rebuild the complex strips and price a gain-blind response.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pick265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from pick264 import encode,decode,pack,read_column,respond,UNIT,DEN
from grade254 import load,check
from peel227 import need,encoded,digest,lock,save,mode

SRC = ("PLAN265.md","DELIVERY265.md","pick265.py","swap265.json","angle264.py",
       "pick264.py","prices264.py","pick263.py","sites262.py","double261.py",
       "offer262.py","jet263.py","fan262.py","cut262.py","off265.json",
       "grade254.py","peel227.py")


def run():
    design = load("swap265.json")
    check(design["inputs"])
    choice = design["selected"]
    time,proof = encode(choice)
    f,ids,note,lines = decode(time,proof)
    need(ids==choice["ids"] and all(choice["trace"][-1][k]==v for k,v in note.items())
         and note["upper"]==62019928 and len(ids)==len(set(ids))==102,
         "Certificate")
    t = load("off265.json")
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
    save("pick265.json",encoded(dict(inputs=src,**run())),write)
