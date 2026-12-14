"""Validate paid histories in original coordinates and compare their actual decisions and calibration.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar
"""
from collections import Counter
import json

import numpy as np

from apparatus import HERE,START,SURVEY,CAL,TRAIN,TEST,LIMIT,check,digest,open_record,parent_choice
from fixture import draws,world
from raw_check import physical
from choose_search import ACTIVE,COMPARATORS,FORECAST,unpack
from induction import INITIAL,CALIBRATION,FUTURE,select_orders,winner,score_rules

NAMES = (*ACTIVE,*COMPARATORS)
LEARNING = "31813f57f4ecd1354e9b333d7fb88f45cfa9128bf8a95b57b77ad72473036298"
POLICY = "9cd1e7d8835cc2371397accb97b896c3bf07550ff2d2d658f6c997de1f691453"
RECORD = "compass.hidden_source_session.v1"


def restore(name,pin,kind):
    raw = (HERE/name).read_bytes()
    obj = json.loads(raw)
    r = obj["restoration"]
    check(r["restored"] and r["pre_hash"]==r["post_hash"] and
          r["borrowed_region"][0]==0 and r["borrowed_region"][1]>0,"Damaged borrowed region")
    return open_record(raw,pin,kind)


def exposure(worlds,actions,bits):
    check(len(worlds)==len(actions)==len(bits) and min(actions)>=0 and max(actions)<65 and
          all(((x>>int(a))&1)==b for x,a,b in zip(worlds,actions,bits,strict=True)),
          "Unpurchased observation")


def prefix(row,state):
    a = bytes.fromhex(state["survey"])
    b = bytes.fromhex(state["cal"])
    exposure(row[:SURVEY],INITIAL,a)
    orders = state["orders"]
    check(select_orders(a)==orders and len(set(orders))==6,"Changed shortlist")
    exposure(row[SURVEY:START],[orders[j] for j in CALIBRATION],b)
    return sum(a)+sum(b)


def learn_audit():
    data = restore("learning.holo",LEARNING,"compass.learn_source_rule.v1")
    study = data["study"]
    (loss,rule,selected),values = score_rules(study["examples"])
    check((loss,rule,selected,values)==(study["loss"],study["rule"],study["chosen"],study["search"]),
          "Different construction")
    for i,(pin,r) in enumerate(zip(data["stamps"],study["examples"],strict=True)):
        env = world("binary",0,"stable" if i<12 else "redraw",i%12,True)
        check(pin==env["stamp"],"Different development")
        physical(env)
        prefix(env["rows"],r)
        exposure(env["rows"][START:START+len(FUTURE)],[r["orders"][a] for a in FUTURE],
                 bytes.fromhex(r["more"]))
    return rule


def audit_law(state,rule):
    options = state["models"]
    chosen = winner(options,rule)
    check(state["indices"]==[chosen,chosen,winner(options,[0,4,0]),0],"Changed model choice")
    for candidate in options:
        m = candidate["model"]
        k = len(m["e"])
        check(1<=k<=4 and m["w"] in (1,2,4,8) and
              len(m["q"])==len(candidate["end"])==k and
              all(len(e)==6 and all(0<p<63 for p in e) for e in m["e"]) and
              all(len(q)==k and all(0<p<128 for p in q) for q in m["q"]) and
              min(candidate["end"])>=0 and abs(sum(candidate["end"])-1)<1e-10,
              "Malformed alternatives")
    sizes = [len(options[j]["model"]["e"]) for j in state["indices"]]
    check(all(len(p)==k and min(p)>=0 and abs(sum(p)-1)<1e-10 for p,k in
              zip(state["posterior"],sizes,strict=True)),"Lost posterior")
    return sizes[0],sizes[2]


def decode(log,n):
    block = np.frombuffer(unpack(log),dtype=np.uint8).reshape(-1,2,n)
    return block[:,0],block[:,1]


def session(spec,r,rule,legacy):
    env = world(*spec)
    check(r["source"]==env["stamp"],"Different bank")
    rates,bill = physical(env)
    outcomes = env["rows"]
    state = r["forecasts"]
    setup = prefix(outcomes,state)
    k,full = audit_law(state,rule)
    base,init = decode(r["prior"],3)
    orders,bits = decode(r["active"],8)
    check(len(base)==START and len(orders)==TEST and np.isin(orders[:,:5],state["orders"]).all()
          and (base[:,0]==legacy).all() and (base[:,1]==64).all() and
          (orders[:,5]==legacy).all() and (orders[:,6]==64).all(),"Unmatched policy")
    for j in range(3):
        exposure(outcomes[:START],base[:,j].tolist(),init[:,j].tolist())
    for j in range(8):
        exposure(outcomes[START:],orders[:,j].tolist(),bits[:,j].tolist())
    hidden = np.array(env["state"][START:])
    prediction = np.frombuffer(unpack(state["predictions"]),dtype=np.uint8).reshape(TEST,4)/255.
    results = {}
    for j,name in enumerate(NAMES):
        y = bits[:,j].astype(float)
        a = orders[:,j]
        truth = rates[hidden,a]
        count = int(y.sum())
        opening = setup if j<5 else int(init[:,j-5].sum())
        values = dict(hits=count,prefix=opening,total=opening+count,expected=float(truth.sum()),
                      early=int(y[:TEST//2].sum()),late=int(y[TEST//2:].sum()),
                      switches=int((a[1:]!=a[:-1]).sum()))
        if j<4:
            forecast = prediction[:,j]
            values.update(brier=float(((forecast-y)**2).mean()),
                          rate_error=float(((forecast-truth)**2).mean()))
        results[name] = values
    perfect = rates[hidden].max(axis=1)
    shortlist = rates[hidden][:,state["orders"]].max(axis=1)
    check(all(v["expected"]<=float(perfect.sum())+1e-8 for v in results.values()),"Oracle error")
    return dict(group=spec[0],cohort=spec[1],clock=spec[2],number=spec[3],stamp=r["source"],
                bill=bill,sources=len(rates),states=k,unrestricted=full,
                choices=state["non_greedy"],oracle=float(perfect.sum()),
                shortlist=float(shortlist.sum()),models=len(state["models"]),
                changes=int((hidden[1:]!=hidden[:-1]).sum()),results=results)


def inspect_cohorts(first,second):
    rule = learn_audit()
    legacy = parent_choice()
    rows = []
    expected = {n:digest((HERE/n).read_bytes()) for n in ("choose_search.py","collect_sessions.py")}
    for c,pin in enumerate((first,second)):
        raw = restore(f"locked{c}.holo",pin,RECORD)
        check(raw["cohort"]==c and raw["model"]==POLICY and raw["rule"]==rule
              and raw["sources"]==expected,"Protocol drift")
        if c:
            check(previous==raw["retention"],"Different cold recovery")
        previous = raw["retention"]
        for spec,r in zip(draws(c),raw["rows"],strict=True):
            rows.append(session(spec,r,rule,legacy))
    check(len({z["stamp"] for z in rows})==len(rows)==80,"Lost an installation")
    return rows
