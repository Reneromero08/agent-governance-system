"""Find an actual shadow decision where expiration is necessary for a change of trust.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators
"""
from records import check,LEARN,read
from plans import GATES,flight,unpack,duration
from receipt_audit import inspect
from trust_audit import confirm


def witness(pin):
    study = read("experience.holo",pin,LEARN)
    key,gate = study["data"]["selection"]["proposal"]
    width,bias = GATES[gate]
    check(width>0 and bias==0,"Unexpected learned program")
    # The second policy on validation was the proposed gate. Regenerate
    # on precisely its purchased feedback and check with scalar sums.
    for i,pair in enumerate(study["data"]["validation"]):
        row = pair[1]
        spec = study["reader"]
        design = [key,gate,"policy"]
        actions,bits = inspect(row,design,spec)
        trace = {}
        r = flight(*spec,*design,trace,False)
        order = next(r)
        for a,b in zip(actions.tolist(),bits.tolist(),strict=True):
            check(a==order,"Counterfactual action in record")
            try:
                order = r.send(b)
            except StopIteration:
                break
        check(trace["shadow"]==row["shadow"] and trace["votes"]==row["votes"],"Shadow discrepancy")
        confirm(row,design,(actions,bits),training=True)
        raw = unpack(trace["predictions"])
        votes = unpack(trace["votes"])
        diff = []
        for t in range(len(votes)-1):
            h,c,y,_ = raw[4*t:4*t+4]
            diff.append((c-h)*(c+h-510*y))
            check(diff[-1]==(c-255*y)**2-(h-255*y)**2,"Loss mismatch")
            if t>=width and not votes[t] and votes[t+1] and diff[-1]>0:
                previous = sum(diff[t-width:t])
                expired = diff[t-width]
                updated = sum(diff[t-width+1:])
                check(previous+diff[-1]-expired==updated,"Wrong window")
                if previous+diff[-1]<0<updated:
                    return dict(installation=i,time=duration(key)+t,width=width,
                                temporal=h,constant=c,outcome=y,delta=diff[-1],
                                previous=previous,expired=expired,updated=updated)
    raise ValueError("Missing expiration witness")
