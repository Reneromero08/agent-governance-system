"""Infer the common period from observed differences. Withhold a choice when the evidence is inconsistent or inconclusive.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choose between tied tests and discover which combinations an observation forgets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with directed markings and anonymous detector interventions
"""
from observe import delta,divisors,plan,response
from inputs import check


def infer(events):
    # Each successful nonzero collision generates a subgroup.
    # Other answers can rule out divisors of the common difference.
    from math import gcd
    witness = gcd(*(g for g,equal in events if equal))
    if any(not g and not equal for g,equal in events):
        return dict(status="inconsistent")
    if not witness:
        return dict(status="unresolved")
    live = sorted(p for p in divisors(witness) if all(response(g,p)==answer for g,answer in events))
    return dict(status="identified" if len(live)==1 else "unresolved" if live else "inconsistent",
                witness=witness,live=live)


def apply(bank,tree,ask):
    log = []
    node = tree
    while "pattern" in node:
        a = node["pattern"]
        g = delta(bank,a)
        check(g==node["delta"] and len(log)<8,"Query drift")
        same = ask(a)
        check(type(same) is bool,"A one-bit reply is required")
        log.append([g,same])
        node = node["same" if same else "different"]
    outcome = infer(log)
    if outcome["status"]=="identified":
        check(node["live"]==outcome["live"],"Discrepancy is not decisive")
    return dict(observed=log,decision=outcome)


def controls():
    # Positive, nonbinary signatures force the procedure to handle
    # several facts other than the public circuit's behavior.
    bank = [{0:k} for k in range(1,7)]
    tree = plan(bank)["tree"]
    examples = []
    for m in (2,3,4,5,6,7,0):
        def ask(a):
            total = sum(i+1 for i in a)
            return total==0 if m==0 else total%m==0
        study = apply(bank,tree,ask)
        conclusion = study["decision"]
        check(conclusion["status"]!="identified" or conclusion["live"]==[m],"False identification")
        examples.append([m,study])
    bad = [infer([(2,True),(2,False)]),infer([(1,True)]),infer([(0,False)])]
    check(all(r["status"]=="inconsistent" for r in bad),"Unexplained relation accepted")
    return dict(synthetic=examples,contradictions=bad)
