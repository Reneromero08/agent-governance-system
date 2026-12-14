"""Check decisions with scalar probability sums, altered histories, and a blind-source negative control.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar
"""
from copy import deepcopy
import sys

from observe_results import (CALIBRATION,TRAIN,check,decode,restore,RECORD,draws,world,
                             audit_law,exposure,unpack)
from apparatus import START,TEST
from raw_check import physical


def decision(state,active):
    # Reconstruct probabilities independently of the numpy matrix filter.
    # Check initial decisions each time, including the paid validation tail.
    h = state["models"][state["indices"][0]]
    m = h["model"]
    arms = state["orders"]
    p = [1./len(m["e"])]*len(m["e"])
    indices = range(len(p))
    emission = [[x/63 for x in line] for line in m["e"]]
    steps = 6*m["w"]
    T = [[(int(i==j)*(steps-1)+m["q"][i][j]/sum(m["q"][i]))/steps
          for j in indices] for i in indices]

    def posterior(i,y):
        z = [sum(p[k]*abs((1-y)-emission[k][i])*T[k][j] for k in indices)
             for j in indices]
        weight = sum(z)
        return weight,[x/weight for x in z]

    def reward(distribution,i):
        return sum(distribution[k]*emission[k][i] for k in indices)

    loss = 0.
    for a,b in zip(CALIBRATION[TRAIN:],bytes.fromhex(state["cal"])[TRAIN:],strict=True):
        loss += (reward(p,a)-b)**2
        p = posterior(a,b)[1]
    check(max(abs(x-y) for x,y in zip(p,h["end"],strict=True))<1e-10 and
          abs(loss*1e9/(len(CALIBRATION)-TRAIN)-h["cost"])<.5001,"Wrong validation")
    chosen,received = decode(active,8)
    predictions = unpack(state["predictions"])
    changed = 0
    checked = 0
    for i in range(TEST):
        selected = arms.index(int(chosen[i,0]))
        expected = reward(p,selected)
        check(abs(255*expected-predictions[4*i])<=.500001,"Different forecast")
        # Independently evaluate all 36 ordered pairs at the first
        # 24 and every 251st later decision, including the final stretch.
        if i<24 or i%251==0:
            values = []
            for a in range(6):
                v = reward(p,a)
                for outcome in (0,1):
                    prob,s = posterior(a,outcome)
                    v += prob*max(reward(s,b) for b in range(6))
                values.append(v)
            check(values[selected]>=max(values)-1e-10,"Unjustified order")
            checked += 1
        changed += int(expected+1e-10<max(reward(p,b) for b in range(6)))
        p = posterior(selected,int(received[i,0]))[1]
    check(max(abs(x-y) for x,y in zip(p,state["posterior"][0],strict=True))<1e-10,
          "Lost terminal probability")
    return checked,changed


def bad_claims(rule,rows,tasks):
    neg = 0
    def reject(function,*args):
        nonlocal neg
        try:
            function(*args)
        except ValueError:
            neg += 1
            return
        raise ValueError("Accepted corrupted evidence")
    idx = next(i for i,t in enumerate(tasks) if t[2]=="stable")
    record = rows[idx]
    state = record["forecasts"]
    chosen,received = decode(record["active"],8)
    real = world(*tasks[idx])
    acts = chosen[:,0].tolist()
    bits = received[:,0].tolist()
    exposure(real["rows"][START:],acts,bits)
    bits[0] ^= 1
    reject(exposure,real["rows"][START:],acts,bits)
    bits[0] ^= 1
    reject(exposure,real["rows"][START:],acts+[0],bits)
    altered = deepcopy(state)
    altered["models"][0]["model"]["q"][0][0] = 0
    reject(audit_law,altered,rule)
    altered = deepcopy(state)
    altered["indices"][0] = (altered["indices"][0]+1)%len(altered["models"])
    reject(audit_law,altered,rule)
    altered = deepcopy(state)
    altered["posterior"][0][0] += .01
    reject(decision,altered,record["active"])
    altered = deepcopy(state)
    altered["models"][state["indices"][0]]["cost"] += 5
    reject(decision,altered,record["active"])
    forged = deepcopy(real)
    forged["bank"][0] = forged["bank"][1]
    reject(physical,forged)
    t = real["placements"][START]
    forged = deepcopy(real)
    forged["mapping"][t] ^= 1
    reject(physical,forged)
    return neg


def test(first,second):
    checked = rejected = altered = 0
    blind = 0
    for c,pin in enumerate((first,second)):
        data = restore(f"locked{c}.holo",pin,RECORD)
        tasks = draws(c)
        rejected += bad_claims(data["rule"],data["rows"],tasks)
        for spec,r in zip(tasks,data["rows"],strict=True):
            n,d = decision(r["forecasts"],r["active"])
            checked += n
            altered += d
            if spec[2]=="blind":
                env = world(*spec)
                check(all(z==env["pools"][0] for z in env["pools"]),"Observable control")
                blind += 1
    check(blind==8 and rejected==16,"Missing tests")
    return dict(blind=blind,rejections=rejected,actions=checked,
                forecasts=80*TEST,strictly_informative_choices=altered)


if __name__=="__main__":
    print(test(*sys.argv[1:]))
