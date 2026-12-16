"""Commit anonymous questions before checking archive decisions on either box model.

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B waves77.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
"""
from collections import Counter
from pathlib import Path
from hashlib import sha256
from random import Random
import json
import sys
import numpy as np

from audit77 import packets
from banks77 import encode,intervals
from boxes77 import banks,PINS,read
from grade77 import check,witness
from contextlib import contextmanager
from subprocess import Popen,PIPE

HERE = Path(__file__).resolve().parent
KEY = "96f4d6cdf19e157d885e88b6f3859a5b8c7ea63581a50e54893f18adc9dde6c0"


@contextmanager
def isolated():
    with Popen([sys.executable,"-IB",str(HERE/"ask77.py")],text=True,
               stdin=PIPE,stdout=PIPE) as proc:
        def send(op,*args):
            proc.stdin.write(json.dumps([op,args],separators=(",",":"))+"\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())
        try:
            yield send
        finally:
            proc.stdin.close()
            assert proc.wait()==0


def freeze(filename,x,mode):
    blob = json.dumps(x,sort_keys=True,separators=(",",":")).encode()+b"\n"
    path = HERE/filename
    if mode=="record" and not path.exists():
        with path.open("xb") as f:
            f.write(blob)
    assert path.read_bytes()==blob
    return json.loads(blob),sha256(blob).hexdigest()


def present(boxes):
    order = list(range(2926))
    Random(7727451).shuffle(order)
    for name,(low,high) in boxes.items():
        for m in (6,8):
            a,b = low[order,:m],high[order,:m]
            yield name,m,order,a,b


def counts(q,truth):
    sizes = Counter(q)
    catalog = Counter(v for v,t in zip(q,truth,strict=True) if t)
    sums = Counter(v for v,t in zip(q,truth,strict=True) if not t)
    return dict(single_ids=sum(sizes[k]==1 for k in catalog),
                sum_ids=sum(sizes[k]==1 for k in sums),
                ambiguous=sum(v for k,v in sums.items() if k in catalog),
                ambiguous_singles=sum(v for k,v in catalog.items() if k in sums),
                mixed=sum(1 for k in sums if k in catalog),
                remaining_cross=sum(v*catalog[k] for k,v in sums.items()),
                top=sorted(sizes.values(),reverse=True)[:10])


def examples(lo,hi,plan,send):
    # One actual perturbed transcript per target. Universal safety is
    # checked separately by the pairwise box criterion.
    n,m = lo.shape
    selected = [t for t in range(m) if plan["keep"]>>t&1]
    candidates = []
    for i in range(n):
        trial = (lo[i]+hi[i])//2
        if selected:
            trial[selected[i%len(selected)]] = 10**17
        d = np.zeros(n,dtype=np.int16)
        for k in selected:
            d += (lo[:,k]>trial[k])|(hi[:,k]<trial[k])
        k = np.flatnonzero(d<=1)
        assert i in k
        candidates.append(k.tolist())
    return sum(x==y for x,y in zip(send("execute",plan["question"],candidates),
                                     plan["question"],strict=True))


def run(mode):
    assert sha256((HERE/"policy77.holo").read_bytes()).hexdigest()==KEY
    rule = packets()[0]["fit"]["program"]
    boxes = banks()
    items = []
    with isolated() as send:
        for name,m,order,lo,hi in present(boxes):
            info = intervals(lo,hi)
            plan = send("propose",encode(info,m,1),rule)
            items.append(dict(name=name,m=m,plan=plan))
    pins = {k:sha256((HERE/k).read_bytes()).hexdigest()
            for k in ("waves77.py","boxes77.py","audit77.py","ask77.py","grade77.py")}
    doc,h = freeze("wave_questions77.json",dict(parent=KEY,archive=PINS,inputs=pins,items=items),mode)
    results = []
    with isolated() as send:
        for (name,m,order,lo,hi),item in zip(present(boxes),doc["items"],strict=True):
            assert item["name"]==name and item["m"]==m
            plan = item["plan"]
            info = intervals(lo,hi)
            detail = check(info,m,1,plan)
            truth = np.array(order)<76
            overlap = np.bitwise_count(info)<=2
            cross = overlap[~truth][:,truth]
            if name=="outer":
                assert int(cross.sum())==(len(read("extend")["edges"]) if m==6 else 0)
                assert int(cross.any(1).sum())==(read("grade")["transfer"]["failure_count"] if m==6 else 0)
            common = None
            if plan["challenge"]:
                common = witness(lo,hi,1,*plan["challenge"])
            detail.update(name=name,keep=plan["keep"],witness=common,
                          direct_mixed=int(cross.sum()),direct_sums=int(cross.any(1).sum()),
                          actual=examples(lo,hi,plan,send),**counts(plan["question"],truth))
            print(name,m,detail,flush=True)
            results.append(detail)
    for i in (0,1):
        print("same inner and outer question",items[i]["m"],
              items[i]["plan"]["question"]==items[i+2]["plan"]["question"])
    _,k = freeze("wave_scores77.json",dict(parent=h,results=results),mode)
    print(h,k)


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
