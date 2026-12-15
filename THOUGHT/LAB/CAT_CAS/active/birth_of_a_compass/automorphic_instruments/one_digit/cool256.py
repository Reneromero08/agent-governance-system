"""Complete the alternate setting only after grading the blinded run.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cool256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from pathlib import Path

from grade256 import load,check,evaluate,N
from render256 import render
from peel227 import need,digest,lock,save,mode,encoded


def run():
    judge = load("regrade256.json")
    check(judge["inputs"])
    cold = render(5,{"short":set(range(76)),"long":set()})["short"]
    old = load("sealed256.json")["cold"]["short"]
    need(len(old)==2 and all(cold[k]==v for k,v in old.items()),"Reused packet")
    rows = []
    for i,w in enumerate(judge["rows"][:76]):
        need(i==w["id"] and w["method"]=="thin","Binding")
        z = evaluate(cold[str(i)],w["ref"],"thin",5)
        if w["cold"] is not None:
            need(encoded(z)==encoded(w["cold"]),"Original grade")
        rows.append(z)
    return dict(clean=cold,rows=rows,added=(len(cold)-len(old))*N)


if __name__=="__main__":
    create = mode()
    src = {f:digest(lock(f)) for f in ("MENU256.md","grade256.py","render256.py",
           "observer256.py","sealed256.json","regrade256.json","thin256.py")}
    src["cool256.py"] = digest(Path(__file__).read_bytes())
    v = run()
    from collections import Counter
    print(Counter((w["lower"],w["upper"]) for w in v["rows"]),v["added"])
    save("cool256.json",encoded(dict(inputs=src,**v)),create)
