"""Recheck recorded catalogue rows only after all local grades.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer hidden dimension, reflection and product laws from anonymous trace waves
OFF-FRAME: prime level newspace, small integer weight, real self-adjoint actions, full trace and bounded Fourier tail
"""
from common import *
raw=load("external")
checked=[]
for g,r,p,w in zip(load("grade"),load("sealed"),load("packet"),load("winding"),strict=True):
    n=g["N"]
    terms=[row for row in raw if int(row[0].split(".")[0])==n]
    if not terms:
        continue
    d=sum(int(t[1]) for t in terms)
    need(d==g["d"],"dimension")
    need(all(t[2] in ["0","1"] and t[5] in ["+","-"] for t in terms),"fields")
    need(sum(int(t[1]) for t in terms if t[2]=="1")==w["zero"],"central rank")
    need(sum(int(t[1]) for t in terms if t[5]=="+")==r["minus"],"Fricke")
    for i in (1,2):
        need(sum(int(t[i+2]) for t in terms)==d*Q(p["pair"][i]),"prime trace")
    checked.append(n)
print("external levels",sorted(checked))
