"""Check every answer and exclusion in the underlying coordinates, with independent visit accounting.

FRAME: readout
OFF-FRAME: independent evaluation of previously frozen search decisions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language
"""
from copy import deepcopy
from hashlib import sha256
from math import comb
import json

import networkx as nx

from rank_orders import check
from banks import build
from ground_truth import translated_rows,add,bounded,Eliminate,algebra
from last_layer import ARMS


def physical(problem,r):
    n,D,N,A = problem
    m = len(A)
    words,t = translated_rows(n,D,A,r["initial"])
    rank = Eliminate(words).rank()
    moves,S = r["moves"],r["responses"]
    check(t and all((t&z).bit_count()%2==0 for z in N) and
          all((x&z).bit_count()%2==0 for z in N for x in D)
          and Eliminate(D).rank()+Eliminate(N).rank()==n-1,"Invalid binary contrast")
    check([0,m,rank,m-rank]==r["dimensions"] and len(S)==m and Eliminate(S).rank()==rank and
          len(moves)==m-rank==Eliminate(moves).rank() and add(S,r["initial"])==r["target"]
          and all(not add(words,x) and not add(S,x) for x in moves),"Not the original family")
    return words,t,rank


def predicted(m,k):
    options = [(comb(m,k),0,k)]
    for a in range(1,k):
        x,y = comb(m,a),comb(m,k-a)
        options.append((x+((x+4095)//4096)*y,a,k-a))
    return list(min(options))


def audit_bill(r,words,t,rank,cost):
    m = len(words)
    arms = r["arms"]
    upper = r["initial"].bit_count()
    check(0<cost<=upper and set(arms)==set(ARMS),"Missing case or control")
    p,state = r["plan"],r["state"]
    if p:
        ops = []
        reach = 0
        total = 0
        for k in range(1,upper):
            op = predicted(m,k)
            ops.append(op)
            if total+op[0]>65536:
                break
            total += op[0]
            reach = k
        if reach==upper-1:
            reach = upper
        check(ops==p["operations"] and total==p["complete_bill"] and reach==p["reach"],
              "Wrong coverage or bill")
    else:
        # A fallback is necessarily common across all the frozen orders.
        rank_price = sum(1<<min(q,rank) for q in range(m))
        choices = [1<<(m-rank)]+([rank_price] if (2<<rank)<=4096 else [])
        exact = min(choices)
        if exact<=65536:
            check(arms["parent"]["visits"]==exact,"Exhaustive price")
            reach = upper
        else:
            # At these input sizes one layer fits in storage and two
            # layers in the scan, giving the parent's three-layer guarantee.
            check(m<4096<m+comb(m,2) and 2*m+comb(m,2)<=65536<m+comb(m,2)+comb(m,3),
                  "Different prefix regime")
            reach = 3
    if not state:
        check(r["orders"] is None and all(v==arms["parent"] for v in arms.values()),
              "Interfered with earlier decision")
    else:
        x,y = comb(m,2),comb(m,3)
        length = 65536-total-4096
        check(p and reach==4 and x>4096 and 0<length<y and ops[-1][1:]==[2,3]
              and state["shape"]==[x,y,4096,length] and state["prefix"]==total and cost>=5,
              "Different partial case")
        choice = [1,5] if 3*4096>=2*x else [1,3]
        expected = dict(parent=[0,0],learned=choice,constant=[1,3],reverse=[0,1],
                        shuffle=[8,8],left_only=[choice[0],0],right_only=[0,choice[1]])
        check(r["orders"]==expected,"Changed order")
    for arm in arms.values():
        mask,calls = arm["mask"],arm["visits"]
        check(0<calls<=65536 and 0<=arm["peak"]<=4096,"Resource breach")
        if mask is not None:
            check(mask.bit_count()==cost and add(words,mask)==t,"Wrong optimum")
        else:
            check(calls==65536 and cost>reach,"False refusal")
        if p:
            log = arm["log"]
            check(len(log)==(len(ops) if mask is None else min(cost,upper-1)) and
                  sum(e[0] for e in log)==calls and max(e[2] for e in log)==arm["peak"],
                  "Incorrect charges")
            for k,(visits,passes,slots) in enumerate(log,1):
                price,a,b = ops[k-1]
                check(0<visits<=price and 0<=slots<=4096,"Incorrect scan length")
                if k<cost and k<=reach:
                    check(visits==price,"Skipped lower layer")
                if a:
                    count = comb(m,a)
                    scan = comb(m,b)
                    check(0<passes<=(count+4095)//4096,"Invalid pass count")
                    before = (passes-1)*(4096+scan)
                    take = min(4096,count-4096*(passes-1))
                    check(before+take<visits<=before+take+scan and slots==min(4096,count),
                          "Missing batch load or hit")
                else:
                    check(not passes and not slots,"Direct scan storage")
            if state:
                check(log[:-1]==state["log"] and log[-1][1:]==[1,4096] and
                      sum(e[0] for e in log[:4])==total,"Lost a common lower layer")
    return cost<=reach


def inspect(c,i,spec,row):
    problem,graph,witness = build(c,spec)
    digest = sha256(json.dumps(problem,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    check(digest==row["source"] and row["salt"]==7712887+1009*c+i,"Different source")
    words,t,rank = physical(problem,row)
    count = 0
    if graph is not None:
        g,endpoints = graph
        cost = nx.shortest_path_length(g,*endpoints)
        check(cost==5,"Different graph stratum")
    elif witness is not None:
        cost,count = bounded(words,t,witness)
    else:
        cost = algebra(words,t)
    guarantee = audit_bill(row,words,t,rank,cost)
    return dict(group=spec[0],index=spec[1],cost=cost,initial=row["initial"].bit_count(),
                examined=count,guaranteed=guarantee)


def tamper(c,i,spec,row):
    labels = ("mask","cost","peak","rounds","prefix","move","salt","stream","order")
    for key in labels:
        bad = deepcopy(row)
        arm = bad["arms"]["learned"]
        if key=="mask":
            arm["mask"] = 1
        elif key=="cost":
            arm["visits"] -= 1
        elif key=="peak":
            arm["peak"] = 4097
        elif key=="rounds":
            arm["log"][-1][1] += 1
        elif key=="prefix":
            arm["log"][0][0] -= 1
            arm["visits"] -= 1
        elif key=="move":
            bad["moves"][0] = 0
        elif key=="salt":
            bad["salt"] += 1
        elif key=="stream":
            bad["state"]["shape"][2] += 1
        else:
            bad["orders"]["learned"][1] = 7
        try:
            inspect(c,i,spec,bad)
        except ValueError:
            continue
        raise ValueError("Accepted bad "+key)
    return len(labels)
