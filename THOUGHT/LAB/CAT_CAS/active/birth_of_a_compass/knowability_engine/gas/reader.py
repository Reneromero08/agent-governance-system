"""Apply the pinned public decoder, with no generator or key access.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from design import N,S,C,calibration,check,save,load
from flint import arb as R,arb_mat,ctx
from math import isqrt
ctx.prec=192
ctx.threads=1
OUT=1<<48


def recover(words,tapes):
    # For these indices C_1(n) is one at squares and zero otherwise.
    # Recover signed class responses by subtracting that common term.
    mat=[]
    for n in range(1,N+1):
        price=R(n)**(R(5)/4)
        mat.append([int(isqrt(n)**2==n)-price*t.get(str(n),0)/S for t in tapes])
    obs=arb_mat(mat)
    x=(arb_mat(words.T.tolist())*obs)*(R(OUT)/C)
    return [[int((x[i,j]+R(1)/2).floor().unique_fmpz()) for i in range(x.nrows())]
            for j in range(x.ncols())]


if __name__=="__main__":
    words,info=calibration()
    check(info==load("design"),"decoder changed")
    from design import HERE
    from hashlib import sha256
    import json
    data=(HERE/"records.jsonl").read_bytes()
    check(sha256(data).hexdigest()==load("tape")["records"],"channel digest")
    out=recover(words,[json.loads(t) for t in data.splitlines()])
    save("answers",dict(denominator=OUT,lines=out))
    print(len(out),"packets",len(out[0]),"fields")
