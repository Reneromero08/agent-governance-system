"""Post-test diagnostic. Can the retained readings admit a different future?

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run46.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, test forgetting using the worlds an incomplete rule can generate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from link46 import fetch, require, old, historical, pick, transform, PRIMARY, FUTURE
from measure46 import measure, vote, WINDOW
from peer45 import window
from run46 import settings, schedules, LONG, START
from memory45 import project


def challenge(rows,proposal):
    # Filtered blanks are unconstrained. Probe all widths and both signs
    # symbolically. The last paid job was never an input to the predictor.
    known = [(t-(WINDOW-1),x) for t,x in rows if x]
    target = dict(p=proposal[0],cycle=proposal[1])
    projected = [project(target,t) for t in range(1,FUTURE+1)]
    count = 0
    direct = possible = None
    visits = 0
    for d in range(1,57):
        for p in (1,-1):
            cells = [0]*d
            for offset,x in known:
                visits += 1
                q,j = divmod(offset,d)
                val = x*p if q%2 else x
                if cells[j] and cells[j]!=val:
                    break
                cells[j] = val
            else:
                count += 1
                state = dict(p=p,cycle=cells)
                for t,z in enumerate(projected,1):
                    visits += 1
                    value = project(state,t)
                    if value==z:
                        continue
                    if value and direct is None:
                        direct = [d,p,t]
                    if possible is None:
                        full = [v or 1 for v in cells]
                        q,j = divmod(t,d)
                        full[j] = -z*(p if q%2 else 1)
                        witness = dict(cycle=full,p=p)
                        require(all(project(witness,k)==x for k,x in known) and
                                project(witness,t)==-z,"bad alternative")
                        possible = [d,p,t,full]
    return dict(feasible=count,alternative=possible,direct=direct,visits=visits,
                fits=all(project(target,k)==x for k,x in known))


def verify():
    data,_ = fetch("predictions46")
    scores,_ = fetch("scores46")
    ranking = settings()["learned"]
    actions,_ = old("actions45")
    base = (None,((4,1027,2085),1),None,(16,96,56,1))
    memory = ((4,1,1,0),18)
    code,rule,*_ = historical()
    buckets = {k:Counter() for k in ("primary","alias","change")}
    bill = 0
    for i,bag in enumerate(data["archive"]):
        seed = START+10*i
        material = window(seed,code,rule,WINDOW)
        for name,sides in schedules(seed):
            if name in ("fair","late"):
                continue
            _,book = pick(material,sides[LONG-WINDOW:LONG])
            out,meta,trail,calls,_ = measure(book,base,memory,actions["fit"]["terms"],ranking)
            require(out==bag[name]["terms"]["learned"] and
                    meta==bag[name]["notes"]["learned"],"different buyer")
            if not out[0]:
                continue
            rows = [*[(t,*x) for t,x in enumerate(trail)],*calls]
            seen = [(t,transform((vote(a,s),(a,1024+s,2048+f)),base[1][0][1:])) for t,a,s,f in rows]
            decision = challenge(seen,out[0])
            bill += decision["visits"]
            # Only here expose the withheld signs for this diagnostic.
            state = dict(p=out[0][0],cycle=out[0][1])
            exact = all(project(state,t)==2*y-1 for t,y in enumerate(sides[LONG:],1))
            key = "primary" if name in PRIMARY else name
            c = buckets[key]
            tag = "contradicted" if not decision["fits"] else (
                "ambiguous" if decision["alternative"] else "unique")
            c[(tag,"right" if exact else "wrong")] += 1
            if decision["direct"]:
                c["direct"] += 1
            if decision["alternative"]:
                if decision["alternative"][0]==2*len(out[0][1]):
                    c["double_right" if exact else "double_wrong"] += 1
                elif not exact:
                    c["other_wrong"] += 1
    for key,c in buckets.items():
        for flag,grade in (("right","exact"),("wrong","wrong")):
            require(sum(c[t,flag] for t in ("ambiguous","unique","contradicted"))==
                    scores["totals"][key+"/learned"][grade],"missing row")
        print(key,dict(c))
    print("extra scalar visits",bill)


if __name__=="__main__":
    verify()
