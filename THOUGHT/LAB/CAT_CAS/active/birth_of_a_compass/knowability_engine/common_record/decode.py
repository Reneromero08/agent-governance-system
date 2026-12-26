"""Answer from stored records. No evaluation of L-functions, key, or truth.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from archive import read,save,need,pin
from encoder import LANG,T


def from_local(row,certificate):
    if certificate["status"]!="separated":
        return None
    z=sum(w*x for w,x in zip(certificate["w"],row,strict=True))
    return int(2*z>certificate["lo"]+certificate["hi"])


def mass5(record):
    need(len(record)==5,"wrong field register")
    return record+[T-sum(record)]


def from_five(record,m):
    return int(2*sum(x for j,x in enumerate(mass5(record)) if m>>j&1)>T)


def from_four(record,m):
    outer=m&31
    if not outer:
        return None
    bary=record+[T-sum(record)]
    z=sum(x for j,x in enumerate(bary) if m>>j&1)
    return int(10*z>outer.bit_count()*T)


def contrasts(record,questions):
    v=mass5(record)
    return [sum(a*b for a,b in zip(q,v,strict=True)) for q in questions]


def run():
    q=read("questions")
    need(q["origin"]==pin("recordings.json"),"packet binding")
    bounds=read("late_bounds")["scores"]
    results=[]
    for p,views in read("recordings"):
        row={name:[from_local(views[name],z[name]) for z in bounds[p]] for name in LANG}
        row["four"]=[from_four(views["four"],m) for m in q["cuts"]]
        row["five"]=[from_five(views["five"],m) for m in q["cuts"]]
        row["signed"]=contrasts(views["five"],q["contrasts"][p])
        results.append(row)
    save("calls",dict(calls=results,query=pin("questions.json"),bounds=pin("late_bounds.json")))


if __name__=="__main__":
    run()
