"""Test whether fitting the first hidden coefficient at every trial removes spurious local optima.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh profile220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize_scalar

from band220 import CEILING, WIDTH, SEALED, check, committed, finish, options, pins, preflight, require, translated
from band218 import routed
from choose188 import blind_map, loan
from forecast202 import alarms
import anchor200
import forecast200 as base
import forecast206
import reach218
import retry210
import search198
import shift212 as shift
import sparse214
from window import grid

SRC = ("profile220.py","PROFILE220.md","eleven.json","search198.py","anchor200.py","forecast200.py",
       "forecast202.py","forecast206.py","retry210.py","../node_guard/window.py",*reach218.SRC,*sparse214.SRC)
ARMS = ("fixed","profile")


def sweep(v,line,kernel):
    calls = 0
    def loss(radius):
        nonlocal calls
        f = np.exp(search198.gamma_log(line,radius)-search198.gamma_log(2.5,radius).real)
        z = ((v*f)@kernel).real
        residual = z+z[:,::-1]
        d = residual[0] if len(v)==1 else search198.eliminate(*residual)[0]
        norm = z[0]@z[0]
        calls += 1
        require(norm>0,"Zero column")
        return float(d@d/norm)
    samples = np.arange(32,4*CEILING+1)/4
    values = [loss(float(x)) for x in samples]
    minima = [j for j in range(1,len(values)-1) if values[j]<=min(values[j-1],values[j+1])]
    candidates = [(values[j],float(samples[j])) for j in (0,-1)]
    for j in (0,*minima,len(samples)-1):
        center = float(samples[j])
        lr = (max(-.25,8-center),min(.25,CEILING-center))
        sol = minimize_scalar(lambda t:loss(center+t),bounds=lr,method="bounded",options={"xatol":1e-11})
        require(sol.success and np.isfinite(sol.fun),"Failed search")
        candidates.append((float(sol.fun),center+float(sol.x)))
    chosen = []
    for y,r in sorted(candidates):
        if all(abs(t-r)>=.02 for _,t in chosen):
            chosen.append([y,r])
        if len(chosen)==16:
            break
    return dict(calls=calls,columns=len(v),products=calls*len(v)*kernel.size,
                minima=len(minima),candidates=chosen)


def local(packet,powers,sites,record):
    tries = []
    for _,r in record["candidates"]:
        with patch.object(search198,"locate",return_value=dict(global_r=r)):
            t = anchor200.anchor(packet,powers,sites)
        flags = alarms(t)
        w = t["fit"]["wide"]
        if w["defect"]>1e-4:
            flags.append("defect")
        if not 8<=w["r"]<=CEILING:
            flags.append("outside")
        tries.append(dict(fit=t["fit"],ranks=t["ranks"],alarms=flags))
        if not flags:
            break
    return dict(**record,steps=tries,accepted=bool(tries and not tries[-1]["alarms"]),
                local_calls=sum(t["fit"]["wide"]["evaluations"] for t in tries))


def search(job):
    i,packet,line,kernel,powers,sites = job
    x,receipt = loan([q/1e6 for q in packet])
    spec = base.Dirichlet(shift.P[:11],x).evaluate(line)
    values = np.stack([spec,search198.column(x,spec)])
    values[:,[0,-1]] *= .5
    out = dict(packet=i,receipt=receipt)
    for k,arm in enumerate(ARMS,1):
        out[arm] = local(packet,powers,sites,sweep(values[:k],line,kernel))
    return out


def run(args):
    preflight(args.write)
    committed(*SEALED)
    args.workers = 1
    src = pins(*SRC)
    packets = check("eleven.json")["packets"]
    with translated(reach218):
        ids = [s["packet"] for s,_ in reach218.read() if s["abstained"] or
               set(s["fit"]["faults"]) & {"dr","rank"}]
        line,kernel = grid(WIDTH,8)
        power = np.exp(-line[:,None]*np.log(np.arange(1,513)))
        with routed(base,anchor200),base.band():
            sites = base.kernels(line)
            rows = blind_map(search,[(i,packets[i],line,kernel,power,sites) for i in ids],args)
        for r in rows:
            print(r["packet"],[(k,r[k]["accepted"],len(r[k]["steps"]),r[k]["steps"][-1]["fit"]["wide"])
                               for k in ARMS],flush=True)
        traces = [dict(packet=r["packet"],**r["profile"]) for r in rows]
        with routed(retry210,forecast206):
            add = retry210.extend(packets,traces,args)
        if add:
            contour = sparse214.BoundedContour.build(1.50,1216)
            jobs = [(v["packet"],packets[v["packet"]],v["extension"]) for v in add]
            with patch.object(shift,"ARMS",{"108":shift.ARMS["108"]}), \
                    patch.multiple(shift.joint,LAST=shift.LAST,P=shift.P),patch.object(shift.design,"LAST",shift.LAST):
                forecasts = blind_map(lambda j:sparse214.predict(j,contour),jobs,args)
            for t,s in zip(add,forecasts,strict=True):
                t["sparse"] = s
                print("Refit",t["packet"],s["fit"]["faults"],flush=True)
    finish("profile.json",src,args.write,rows=rows,additions=add,
           scope="Supplement only. Profiling and fixed control each use 8 to 222 and eleven inputs. "
                 "No original forecast or endpoint decision is changed.")


if __name__=="__main__":
    run(options(__doc__))
