"""Does the seventh harmonic of prime two explain the large clean error at 127?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh harmonic224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use the recovered coordinates to remove cross-talk
BRANCH_STATUS: OPEN
OFF_MOONSHOT: retrospective diagnosis of synthetic finite products
OFF-FRAME: predicts frequency leakage from an estimated smaller prime
"""
from math import log, pi, sin

from digitbase import HERE, check, finish, options, pins, require
from shared_log import A,P
from filter224 import hidden, SIGMA


def harmonic(x,k):
    # The two roots have product one and sum x. Recover the sum
    # of their kth powers without taking inverse trig functions.
    a,b = 2,x
    for _ in range(k):
        a,b = b,x*b-a
    return a


def correction(length,order,p,q,k,x):
    n = q**k
    def H(d):
        t = pi*d/A
        return (sin(length*t)/(length*sin(t)))**order
    return (p/n)**SIGMA*harmonic(x,k)/k*(H(log(n/p))+H(log(n*p)))


def run(args):
    name = "harmonic224.json"
    require(not args.write or not (HERE/name).exists(),"Existing diagnostic")
    keys = ("filter224","verify_filter224","t224_eleven","t224_weights")
    src = pins("harmonic224.py","filter224.py","shared_log.py",*(f+".json" for f in keys))
    data,cert,inputs,ws = [check(k+".json") for k in keys]
    grid = data["design"]
    p = grid["prime"]
    require(p==127 and cert["rows"][P.index(p)]["worst_term"]==128,"Wrong bottleneck")
    rows,stats = {},{}
    for label,items in data["rows"].items():
        if label=="short":
            continue
        out = []
        for item in items if args.write else reversed(items):
            i = item["packet"]
            estimates = list(map(float,item["estimates"]))
            # No grading weights enter the two predicted corrections.
            def predict(q,k):
                return correction(grid["length"],grid["order"],p,q,k,estimates[P.index(q)])
            main,control = predict(2,7),predict(5,3)
            y = estimates[P.index(p)]
            value = y-main
            truth = hidden(i,inputs,ws)[P.index(p)]
            err = y-truth
            out.append(dict(packet=i,raw=err,from128=main,from125=control,
                            corrected=value-truth,alternative=y-control-truth))
        out.sort(key=lambda x:x["packet"])
        rows[label] = out
        worst = {k:max(abs(a[k]) for a in out) for k in ("raw","corrected","alternative")}
        stats[label] = dict(worst=worst,improve=sum(abs(a["corrected"])<abs(a["raw"]) for a in out))
        print(label,stats[label])
    finish(name,src,args.write,rows=rows,summary=stats,scope="After seeing the clean peak at 127, "
           "subtract the response predicted from the estimate at 2. Use the cube of 5 as a separate "
           "nearby harmonic control. Same stored estimates rounded to 12 places. Synthetic data only.")


if __name__=="__main__":
    run(options(__doc__))
