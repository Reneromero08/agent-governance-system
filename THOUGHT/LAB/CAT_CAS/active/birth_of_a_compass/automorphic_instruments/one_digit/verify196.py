"""Replay every optimal basis without optimization and audit the mixed-sensor theorem.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as F
from unittest.mock import patch
import subprocess

from band196 import P, TARGETS, check, finish, options, pins, require
from questions196 import SOURCE, details, problem, interval
from verify_bit194 import value, section
from mixed196 import GOAL, sensor
from theory194 import find_lean_binary, proof
from digitbase import check as prior, pins as hashes


def verify_bounds(X,B,y,boxes):
    require(len(boxes)==3,"Target count")
    for j,box in enumerate(boxes):
        order = list(range(4))
        order[j],order[2] = order[2],order[j]
        A = [[row[k] for k in order] for row in X]
        L,U = [value(A,B,y,s,box[k]) for s,k in ((-1,"lower"),(1,"upper"))]
        require((L,U)==interval(box) and L<=U and float((U-L)/2)==box["radius"],"Wrong bounds")
    return L,U


def verify_single(X,B,y,L,U,single):
    choices,counts = [],Counter()
    require(set(single["rows"])==set(map(str,P)),"Missing coordinate")
    for j,p in enumerate(P):
        row = single["rows"][str(p)]
        counts[row["verdict"]] += 1
        if row["verdict"]=="cut":
            c,o = F(row["cut"]),row["orientation"]
            require(o in (-1,1),"Orientation")
            a,b = [(F(-1),c),(c,F(1))][::o]
            x = section(X,B,y,j,*a,1,row["lower_max"])
            z = section(X,B,y,j,*b,-1,row["upper_min"])
            require(L<=x<=L+GOAL and U-GOAL<=z<=U,"Wrong cut")
            choices.append(p)
        else:
            require(row["verdict"]=="collision","Unresolved single bit")
            c = F(row["reading"])
            x = section(X,B,y,j,c,c,-1,row["low"])
            z = section(X,B,y,j,c,c,1,row["high"])
            require(L<=x<=z<=U and x<U-GOAL and z>L+GOAL,"Wrong collision")
            require((z-x>GOAL)==row["unlimited_fails"],"Strong obstruction")
            counts["strong"] += int(z-x>GOAL)
    require(choices==single["choices"],"Sensor selection")
    return counts


def verify(write):
    src = pins(*SOURCE,"questions.json","Mixed.lean","verify196.py","verify_bit194.py",
               "verify188.py","theory194.py","budget192.py")
    src.update(hashes("prime_budget.json","t194_theory.json"))
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Wrong kernel")
    theorem = proof("Mixed",("necessary","sufficient","interior"))
    require(prior("t194_theory.json")["bounds"]["conditional_01_through_47"][1]<4_000_000_000,
            "Gas premise")
    data = check("public.json")
    g = check("predictions.json")
    questions = check("questions.json")["rows"]
    jobs = list(zip(data["packets"],g["rows"]["moving"],g["fits"],questions,strict=True))
    counts = Counter()
    n = len(jobs)
    require(tuple(data["primes"])==P,"Changed prime order")
    with patch("mixed196.locate",side_effect=ValueError("Re-optimization forbidden")):
        for packet,original,fits,row in (jobs if write else jobs[::-1]):
            w,fit = original["fit"]["wide"],fits["values"]["shared"]
            X,B,y,c,receipt = problem(packet,w,fit)
            require(receipt==row["receipt"],"Changed receipt")
            L,U = verify_bounds(X,B,y,row["boxes"])
            require(row["gas"]==details(row["boxes"]),"Changed gas forecast")
            if U-L<=GOAL:
                require(row["single"] is None and row["mixed"] is None,"Redundant question")
                continue
            counts.update(verify_single(X,B,y,L,U,row["single"]))
            mix = row["mixed"]
            replay = sensor(X,B,y,L,U,c,basis=(mix["free"],mix["signs"]))
            require(replay["pivots"]==0 and replay==dict(mix,pivots=0),"Changed mixed optimum")
            require(not row["single"]["choices"] or F(mix["value"])<=GOAL,"Nonmonotone access")
            counts["paired"] += 1
    counts["bounds"] = n*2*len(TARGETS)
    counts["restricted"] = 2*(counts["cut"]+counts["collision"])
    print(theorem["status"],counts)
    finish("verification.json",src,write,counts=dict(counts),theorem=theorem,version=version,
           scope="Rational sensor theorem and exact certificates for the fixed linear systems.")


if __name__ == "__main__":
    verify(options(__doc__).write)
