"""Isolated full-template comparator. No candidate or calibration data go to the reader.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: full pure wave model plus the same observed and query readings.
VERIFICATION INPUTS: no truth needed until audit25.
"""
from units25 import TRAIN,MENU,N,read,save,pin,need
from waves25 import mode_rows,grid,center,get,ctx
from phase25 import real_rows,sub,solve,M,packed,pivots,mid


def sealed():
    need(pin("predictions.json")=="606bc315166332c578c4697be7661a233f2568d0bd5d9fb1437882a5eedfe7c2",
         "forecast seal")


def all_labels():
    return [(g,j) for g in MENU for j in
            ([0] if g[0]=="Q" else range(1,len(grid(int(g[1:])))))]


def main():
    sealed()
    labels=all_labels()
    k=len(labels)
    raw=mode_rows(labels,TRAIN)
    ctx.prec=320
    words=[[center(z) for z in row] for row in raw]
    A=real_rows(words)
    rows=pivots(mid(A).T)[:k]
    B=sub(A,rows,range(k))
    outputs=[]
    for y,z in zip(read("observed")["panels"],read("queries")["panels"],strict=True):
        samples=real_rows([a+b for a,b in zip(y,z,strict=True)])
        weights=solve(B,M([samples[i] for i in rows]))
        outputs.append(packed(weights.transpose()))
    calls={tag:sum(get(g,t)[1] for g in MENU if g[0]==tag for t in TRAIN) for tag in ("Q","C")}
    print(k,"templates",len(rows),"rows",calls,flush=True)
    save("dictionary",dict(labels=labels,rows=rows,templates=words,weights=outputs,
                           calls=calls,seal=pin("predictions.json")))


if __name__=="__main__":
    main()
