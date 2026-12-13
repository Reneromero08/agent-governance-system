"""Predict complex ratios from prime data and from unnormalized integer wave samples.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B gas196.py predict --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from statistics import median

import numpy as np
from scipy.special import loggamma

from band196 import P,TARGETS,ARMS,check,finish,options,pins,require
from choose188 import blind_map,loan
from exchange188 import align

SRC = ("GAS196.md","gas196.py","choose188.py","public.json","predictions.json")
POINTS = (2.5,3.5,4.5,2.5+1j,2.5+5j,2.5+20j,2.5+50j,2.5+100j)
METHODS = ("prefix","moving_product","shared_product","moving_wave","shared_wave")


def pairs(z):
    require(np.isfinite(z).all(),"Nonfinite gas prediction")
    return [[float(x.real),float(x.imag)] for x in z]


def product(weights):
    primes = (*P,*TARGETS)[:len(weights)]
    q = np.exp(-np.outer(POINTS,np.log(primes)))
    f = np.prod(1/(1-np.array(weights)*q+q*q),axis=1)
    return pairs(f[1:]/f[0])


def radial(b,r):
    require(len(b)==1025 and b[0]==0,"Not a stored wave")
    s = np.array(POINTS)
    moments = (2*np.sinh(np.outer(s-.5,np.arange(1025)*(15/4096))))@np.asarray(b,dtype=float)
    correction = ((s+1)*np.log(np.pi)-loggamma((s+1+1j*r)/2)-loggamma((s+1-1j*r)/2))
    return pairs((moments[1:]/moments[0])*np.exp(correction[1:]-correction[0]))


def predict(job):
    packet,*rows = job
    x,receipt = loan([q/1e6 for q in packet])
    estimates = {"prefix":product(x)}
    for method,row in zip(ARMS,rows,strict=True):
        w = row["fit"]["wide"]
        estimates[method+"_product"] = product([*x,*w["raw"]])
        estimates[method+"_wave"] = radial(row["b"],w["r"])
    return dict(receipt=receipt,estimates=estimates)


def run(args):
    src = pins(*SRC)
    data = check("public.json")
    require(tuple(data["primes"])==P,"Prime order")
    rows = check("predictions.json")["rows"]
    jobs = list(zip(data["packets"],*(rows[k] for k in ARMS),strict=True))
    preds = blind_map(predict,jobs,args)
    finish("gas_predictions.json",src,args.write,points=pairs(POINTS[1:]),rows=preds)


def errors(values,reference):
    return [abs(complex(float(a),float(b))/z-1) for (a,b),z in zip(values,reference,strict=True)]


def stats(xs):
    return dict(maximum=max(xs),median=median(xs),n=len(xs))


def score(write):
    src = pins(*SRC,"exchange188.py","gas_predictions.json","gas_direct.json","catalogue.json",
               "direct.json")
    forms = align(check("catalogue.json")["forms"],check("public.json")["packets"])
    direct = check("direct.json")["forms"]
    truth = check("gas_direct.json")
    audited = {x["index"]:x for x in truth["forms"]}
    forecast = check("gas_predictions.json")
    require(forecast["points"]==truth["points"]==pairs(POINTS[1:]),"Wrong sites")
    require(len(audited)==len(direct)==len(forms)==len(truth["forms"]),"Coverage")
    for row in direct:
        require(row["searches"]==audited[row["index"]]["searches"],"Independent zeros changed")
    scores = []
    for f,row in zip(forms,forecast["rows"],strict=True):
        ref = audited[f["index"]]
        a,b = ref["ratios"]
        expected = [complex(float(u),float(v)) for u,v in b]
        require(all(abs(z)>0 and np.isfinite(z) for z in expected),"Invalid reference ratio")
        require(set(row["estimates"])==set(METHODS),"Method lost")
        es = {k:errors(x,expected) for k,x in row["estimates"].items()}
        scores.append(dict(index=f["index"],discrepancy=errors(a,expected),errors=es))
    gaps = [max(t["discrepancy"]) for t in scores]
    summary = {}
    for k in METHODS:
        runs = [t["errors"][k] for t in scores]
        summary[k] = dict(all=stats(sum(runs,[])),by_site=[stats(v) for v in zip(*runs,strict=True)],
                          by_state=stats([max(r) for r in runs]))
    wins = {k:sum(max(t["errors"][k+"_wave"])<max(t["errors"][k+"_product"]) for t in scores)
            for k in ARMS}
    tests = dict(mesh=max(gaps)<=1e-7,
                 product=summary["shared_product"]["all"]["median"]<summary["prefix"]["all"]["median"],
                 median=summary["shared_wave"]["all"]["median"]<summary["shared_product"]["all"]["median"],
                 states=wins["shared"]*10>=len(scores)*9,
                 absolute=summary["shared_wave"]["all"]["maximum"]<1e-5)
    print(max(gaps),wins,tests,{k:v["all"] for k,v in summary.items()})
    finish("gas_score.json",src,write,summary=summary,rows=scores,wins=wins,tests=tests,
           passed=all(tests.values()),mesh=max(gaps),
           scope="Seven ratios per state. Numerical Mellin references through 47.")


if __name__=="__main__":
    args = options(__doc__,("predict","score"))
    if args.stage=="predict":
        run(args)
    else:
        score(args.write)
