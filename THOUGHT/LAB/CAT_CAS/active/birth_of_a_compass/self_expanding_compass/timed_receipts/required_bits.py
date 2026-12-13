"""Infer per-job observation requirements from the failure of the predicted partition.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find an informative instant inside a provably cheapest service with a constant total
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with one additional bit from a depth counter
"""
from collections import Counter

from choose_time import (KIND,PARENT,ROOT,bank,build,check,cli,digest,envelope,ident,
                         loss,model,open_record,predicted_families,previous,
                         refine,reopen,save,transition)

REVISION = "compass.required_observations.v1"


def price_classes(agent):
    edges = set(agent.edges)
    same = [s for s in range(agent.n) if all((min(a^s,b^s),max(a^s,b^s)) in edges
                                           for a,b in edges)]
    check(len(same)==agent.tie,"Inconsistent family")
    return [min(w^s for s in same) for w in range(agent.n)]


def remove_one(allowed,labels):
    # A per-job code using *all* the predicted digits, retaining
    # equality within each job and omitting invariant digits.
    rows = [[] for _ in labels]
    for variables in allowed.values():
        groups = [(1<<len(labels))-1]
        for bit in dict.fromkeys(variables.values()):
            groups = refine(groups,bit)
        for index,group in enumerate(groups):
            while group:
                low = group&-group
                rows[low.bit_length()-1].append(index)
                group ^= low
    witnesses = []
    for i,m in enumerate(allowed):
        classes = {}
        for s,row in enumerate(rows):
            classes.setdefault(tuple(row[:i]+row[i+1:]),{}).setdefault(labels[s],s)
        cell = max(classes.values(),key=len)
        if len(cell)>1:
            witnesses.append(dict(job=m,distinct=len(cell),slots=(len(cell)-1).bit_length(),
                                  sample=list(cell.values())))
    return witnesses


def extend(sequence,groups,allowed,forced,budget,control):
    counts = Counter(m for m,_,_ in sequence)
    edits = []
    tested = 0
    for _ in range(budget-len(sequence)):
        best = None
        for m,variables in allowed.items():
            if control:
                if m in forced:
                    continue
            elif counts[m]>=forced.get(m,1):
                continue
            for (d,j),mask in variables.items():
                if [m,d,j] in sequence+edits:
                    continue
                outcome = refine(groups,mask)
                key = loss(outcome),m,d,j
                tested += 1
                if best is None or key<best[0]:
                    best = key,outcome
        if best is None or not control and best[0][0]>=loss(groups):
            break
        (_,m,d,j),groups = best
        counts[m] += 1
        edits.append([m,d,j])
    return edits,tested


def diagnose(block):
    r = block["rank"]
    agent = model(r)
    _,allowed,_ = bank(agent,build(r,previous()[1]))
    labels = price_classes(agent)
    floor = (len(set(labels))-1).bit_length()
    original = block["policies"]["selected"]
    groups = [int(x,16) for x in block["families"]["selected"]]
    check(predicted_families(agent.n,allowed,original)==block["families"]["selected"],
          "Original prediction drift")
    unresolved = [hex(g) for g in groups if len({label for s,label in enumerate(labels)
                                                  if g>>s&1})>1]
    evidence = remove_one(allowed,labels) if unresolved else []
    forced = {x["job"]:x["slots"] for x in evidence if x["slots"]>1}
    policies = dict(original=original)
    work = {}
    for name in ("repaired","elsewhere"):
        edits,count = extend(original,groups,allowed,forced,floor,name=="elsewhere")
        policies[name] = original+edits
        work[name] = count
    predicted = {name:predicted_families(agent.n,allowed,seq) for name,seq in policies.items()}
    print("Prediction",r,len(unresolved),evidence,policies["repaired"][len(original):],
          {k:len(v) for k,v in predicted.items()},flush=True)
    return dict(rank=r,bound=floor,unresolved=unresolved,evidence=evidence,
                policies=policies,families=predicted,comparisons=work)


def fit(write,pin):
    reopen(PARENT)
    initial = open_record((ROOT/"schedules.holo").read_bytes(),pin,KIND)
    check(initial["parent"]==PARENT,"Different reader")
    rows = [diagnose(b) for b in initial["blocks"]]
    data = dict(schedule=pin,blocks=rows,source={k:digest((ROOT/k).read_bytes()) for k in
                ("SUPPLEMENT.md","required_bits.py","choose_time.py","Timing.lean")})
    raw = envelope(REVISION,data,[transition({},data,"allocate_by_necessity",0)],
                   "keep every placement compatible with the enlarged observation")
    key = save("revised.holo",raw,write)
    check(ident(open_record(raw,key,REVISION))==ident(data),"Bad observation allocation")


if __name__=="__main__":
    fit(*cli(1))
