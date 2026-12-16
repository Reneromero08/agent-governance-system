"""Optional timing. Same fitted laws, excluding I/O, calibration, ranking and deployment.

FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B time76.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register
"""
from statistics import median
from time import perf_counter
from audit76 import open_all
from reader76 import design
from dual76 import compile_pair


def direct(width,words):
    plan,_ = compile_pair(width,words)
    if not plan:
        return None
    return dict(moves=[[(i,j*token) for i,j in plan] for token in (1,2)],
                decoder=[2,0,1,-1,-1])


def original(width,words):
    return design(width,words,3,(2,3,5,7))["program"]


def main():
    _,packet,results = open_all()
    data = [(len(p["menu"][0]),p["laws"]) for p in packet["proposals"]]
    functions = [direct,original]
    logs = [[],[]]
    for k in range(6):
        for i in (k%2,1-k%2):
            start = perf_counter()
            out = [functions[i](w,x) for w,x in data]
            elapsed = perf_counter()-start
            for result,case in zip(out,results["rows"],strict=True):
                expected = case["arms"][0]
                assert bool(result)==bool(expected)
                if expected:
                    assert sum(map(len,result["moves"]))==expected["cost"]
                    assert result["decoder"]==[2,0,1,-1,-1]
            logs[i].append(round(elapsed*1000,4))
    print("milliseconds per 72 paired planning calls")
    for op,values in zip(functions,logs):
        print(op.__name__,values,"median",median(values))


if __name__=="__main__":
    main()
