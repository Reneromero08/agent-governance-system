"""Learn a conditional, reversible change of search order with paid evidence.

FRAME: bridge
CONSTRUCTION INPUTS: horizon, observed verdict, occupied length, incurred cost and purchased replays
VERIFICATION INPUTS: hidden counterfactual traces, oracle regret and cold test workloads
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which changes to a verified observation repay their cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from itertools import product
from operator39 import ACTIONS, require


def policy(start, rival, trigger, slope, margin, patience):
    return (start,rival,trigger,slope,margin,patience)


def play(book, plan, history=False):
    # No label or counterfactual value is read before paying for the job.
    start,rival,trigger,slope,margin,patience = plan
    current = start
    credit,control,experiments,changes,service = 0,0,0,0,0
    trials = 0
    log = []
    for i,(n,answer,fees,_) in enumerate(book):
        left = len(book)-i-1
        paid = fees[current]
        service += paid
        if not left or start==rival:
            continue
        control += 1
        if trigger==1 and answer or trigger==2 and not answer:
            continue
        control += 1
        if paid <= n*slope or left<patience:
            continue
        other = rival if current==start else start
        # Pay to rerun the solved row under a rival program. Its cache
        # is empty. No access to any future answer or workload label.
        price = fees[other]
        experiments += price
        trials += 1
        control += 3
        gain = paid-price
        forecast = left*gain-price-margin*n
        changed = forecast>0
        if history:
            log.append([i,current,other,paid,price,forecast,int(changed)])
        if changed:
            credit += forecast
            current = other
            changes += 1
            control += 1
    return dict(total=service+experiments+control, service=service, replay=experiments,
                control=control, probes=trials, switches=changes, final=current,
                forecast=credit, events=log)


def fixed(j):
    return policy(j,j,0,0,0,0)


def fit(records,initial):
    # Score policies on both short and long prefixes. The alternative,
    # signal to investigate, cost threshold and payback test are free
    # variables of the program. Include the no-action policy.
    cases = [r[:n] for r in records for n in (2,4,8,16)]
    totals = [sum(sum(row[2][a] for row in data) for data in cases) for a in range(len(ACTIONS))]
    base = min(range(len(ACTIONS)),key=totals.__getitem__)
    options = [fixed(j) for j in range(len(ACTIONS))]
    for args in product(sorted({initial,base}),range(len(ACTIONS)),range(3),(0,2,4,8,16),
                        (0,2,8),(1,3,6)):
        if args[0]!=args[1]:
            options.append(policy(*args))
    def rank(plan):
        charges = [play(data,plan) for data in cases]
        return sum(s["total"] for s in charges),sum(s["probes"] for s in charges),plan
    order = sorted(map(rank,options))
    best = order[0]
    print("counterfactual",len(cases),"fixed",base,totals[base],"winner",best,
          "programs",len(order),flush=True)
    require(best[0]<=min(totals),"invalid score")
    return best[-1],dict(fixed=totals,baseline=base,plans=len(order),best=order[:5],
                         evaluated_rows=sum(map(len,cases))*len(order),
                         train_work=sum(sum(sum(row[2]) for row in book) for book in records))
