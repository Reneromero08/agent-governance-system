"""Exact retrospective rank path in the already sealed prime order.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from flint import fmpz_mat,ctx
from ledger22 import read,pin,save,need
ctx.threads = 1


def curve(panel):
    f = panel["field"]
    n = len(f)
    basis = [[int(d==x) for x in f] for d in sorted(set(f))]
    start = len(basis)
    ranks = [start-1]
    added = []
    for idx,row in enumerate(panel["prime"]):
        for field in set(f):
            need(len({v==0 for d,v in zip(f,row) if d==field})==1,"zero varies within field")
        v = [int(x>0) for x in row]
        if len(basis)<n and fmpz_mat(basis+[v]).rank()>len(basis):
            basis.append(v)
            added.append(idx)
        ranks.append(len(basis)-1)
    need(len(basis)==n and fmpz_mat(basis).rank()==n,"exact rank")
    print(n, "extra",len(added), "reached after",added[-1]+1)
    return dict(rank=ranks,independent=added)


if __name__=="__main__":
    q = read("queries")
    save("growth",dict(rows=[curve(p) for p in q["panels"]],questions=pin("queries.json")))
