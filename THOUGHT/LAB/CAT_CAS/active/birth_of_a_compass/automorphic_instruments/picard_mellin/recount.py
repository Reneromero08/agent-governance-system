"""Verify shape and continuity using only the exported integer inequalities.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error recount.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one certified odd eigenline, spatial Mellin integral and critical axis
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window
"""
from copy import deepcopy
from pathlib import Path
import json


def need(value):
    if not value:
        raise ValueError("invalid certificate")


def recount(data):
    n = data["degree"]
    e,h = data["value_error"],data["slope_error"]
    need(n==24 and data["scale"]==10**18 and e>0 and h>0 and len(data["rows"])==12)
    start = 0
    roots = []
    for i,row in enumerate(data["rows"]):
        b = row["bernstein"]
        need(i==row["left"] and len(b)==n+1)
        need(all(type(l)==type(u)==int and l<=u for l,u in b))
        if i==0:
            need(b[0]==[0,0] and all(l>h for l,u in b[1:]))
            start = 1
            need(b[-1][0]>e)
            roots.append([0,0])
            continue
        v = b if start==1 else [[-u,-l] for l,u in b]
        need(v[0][0]>e)
        if v[-1][0]>e:
            need(all(l>e for l,u in v))
            continue
        need(v[-1][1]<-e)
        first = next(j for j,(l,u) in enumerate(v) if u<0)
        for j,(l,u) in enumerate(v):
            # Four times the lower margin, with alpha=first-1/2.
            k = 4*(first-j)-2
            need(min(k*l,k*u)>4*n*e+h)
        start *= -1
        roots.append([i,i+1])
    return roots


if __name__=="__main__":
    data = json.loads(Path("count.json").read_bytes())
    roots = recount(data)
    spatial = json.loads(Path("spatial.json").read_bytes())
    need(roots == [[0,0]]+spatial["brackets"])
    # A successful endpoint score must not suffice on its own.
    for i in range(12):
        broken = deepcopy(data)
        broken["rows"][i]["bernstein"][12] = [0,0]
        try:
            recount(broken)
        except ValueError:
            continue
        raise ValueError("interior damage escaped")
    print("Simple zeros",roots,"and 12 damaged interiors rejected")
