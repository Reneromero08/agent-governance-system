"""Compare abstract instrument replies without opening any quartet outcome.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh train243.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover disconnected ambiguity in anonymous four-row records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: calibrate a recorder on archived waves, holding all quartet outcomes back
"""
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent
P = tuple(permutations(range(4)))
LINKS = tuple(product(range(len(P)),repeat=2))
KEY = "Study243/calibration/one"
MODEL = "trained243.json"


def hide(w,key=KEY):
    p,u = w
    ids = sorted(range(12),key=lambda i:sha256(f"{key}/{i}".encode()).digest())
    return tuple(sorted(tuple(sorted((ids[i],ids[4+j],ids[8+P[u][j]])))
                        for i,j in enumerate(P[p])))


def message(w):
    p,u = w
    v = [P[u][j] for j in P[p]]
    # Independent of packet feasibility and all wave readings.
    return sum(x>y for i,x in enumerate(v) for y in v[i+1:])%2,u


def lesson(key=KEY):
    index = {hide(w,key):w for w in LINKS}
    bags = sorted(index,key=lambda w:sha256((key+repr(w)).encode()).digest())[:24]
    with subprocess.Popen([sys.executable,"-I","-B",str(BASE/"reader243.py")],
                          text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as worker:
        worker.stdin.write(json.dumps(bags)+"\n")
        worker.stdin.flush()
        count = 0
        for line in worker.stdout:
            item = json.loads(line)
            if "result" in item:
                result = item["result"]
                break
            a,b = [index[tuple(map(tuple,row))] for row in item["ask"]]
            count += 1
            worker.stdin.write(json.dumps(message(a)==message(b))+"\n")
            worker.stdin.flush()
        worker.stdin.close()
        if worker.wait()!=0 or len(result["queries"])!=count:
            raise ValueError("Anonymous learner failed")
    return dict(inputs={p:sha256((BASE/p).read_bytes()).hexdigest() for p in
                        ("train243.py","reader243.py","blind_atoms242.py")},
                key=key,bags=bags,model=result)


if __name__=="__main__":
    from peel227 import mode,save,encoded
    write = mode()
    data = lesson()
    print({k:v for k,v in data["model"].items() if k not in ("classes","moves")})
    save(MODEL,encoded(data),write)
