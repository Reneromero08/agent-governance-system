"""After grading only. Can a real change be erased without changing the observations?

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run55.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to reconsider an inherited rule and compress competing explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
from collections import Counter,defaultdict
from functools import lru_cache
from source55 import require,fetch,seal,inspect,pin,HERE,WINDOW,HORIZON
from run55 import historical,worlds,window,LONG,FIRST,restore,READER,PAIRS,TRI,FIVE,SEVEN,DOUBLE
from fifteenth55 import load
from divisors54 import truth
from bridge49 import vote,transform,paid,read


def diagnose(mode):
    _,(delay,_,_,_),_,rules,level,feature,learner,params,key = load()
    atoms = [*learner[0],*rules]
    edits = params[0][1][0][1:]
    bags,tags = restore()
    grade,ref = fetch("results55")
    require(tags==grade["sources"] and key==READER,"source")
    code,rule,*_ = historical()
    groups = defaultdict(Counter)
    witnesses = []
    work = Counter()
    for i,bag in enumerate(bags):
        seed = FIRST+10*i
        material = window(seed,code,rule,WINDOW)
        schedules = dict(worlds(seed))
        @lru_cache(None)
        def reading(t,a,bit):
            jobs,books = material[bit]
            s,f = books[t][3][a],books[t][2][a]
            y = transform((vote(a,s),(a,1024+s,2048+f)),edits)
            for site,fee,mult in atoms:
                if not y and (site,fee)==(s,f):
                    y = mult*(2*a-33)
            v = k = asked = 0
            work["counterfactuals"] += 1
            if not y:
                asked = 1
                h = paid(jobs[t],a,s,f,code,rule)
                work["handle"] += f
                v,k = read(h,feature[:2])
                y = v*feature[2]
            return (t,a,s,f,asked,v,k),y
        for (plain,name),m in ((PAIRS,2),(TRI,3),(FIVE,5),(SEVEN,7),(DOUBLE,3)):
            base,changed = (schedules[k][LONG-WINDOW:] for k in (plain,name))
            d,p = truth(base)
            w = m*d
            flips = {t%w for t,(x,y) in enumerate(zip(base,changed,strict=True)) if x!=y}
            require(len(flips)==(2 if name==DOUBLE[1] else 1) and
                    all((t%w in flips)==(x!=y) for t,(x,y) in enumerate(zip(base,changed,strict=True))),
                    "ambiguous edit")
            entry = bag[name]
            note = entry["notes"]["active"]
            table = entry["rows"]["active"][0]
            observed = dict(inspect(entry,feature,learner,rules,params))
            purchases = {r[0]:r for r in note["witness"]}
            target = [2*x-1 for x in changed[WINDOW:]]
            status = "right" if table and table[1][1:]==target else ("wrong" if table else "abstain")
            count = groups[name+"/"+status]
            count["cases"] += 1
            readings = []
            for slot in sorted(flips):
                ticks = range(slot,WINDOW-1,w)
                bought = [t for t in ticks if t in purchases]
                touched = [t for t in bought if t in observed]
                raw = projected = potential = after = 0
                for t in ticks:
                    can = False
                    for a in (16,17):
                        u,y = reading(t,a,changed[t])
                        v,z = reading(t,a,base[t])
                        can |= y!=z
                        if t in purchases and a==purchases[t][1]:
                            require(list(u)==purchases[t] and y==observed.get(t,0),"reconstruction")
                            raw += u!=v
                            projected += y!=z
                    potential += can
                    after += can and t>=delay
                require(not touched or projected,"sign paradox")
                # All choices and subsequent purchases are deterministic in the
                # projected prefix. The final unobserved fee is checked separately.
                same_last = ((WINDOW-1)%w!=slot or
                    material[base[WINDOW-1]][1][-1][2][note["witness"][-1][1]]==note["last"])
                alternate = [v*(-1 if t%w==slot else 1) for t,v in enumerate(target,WINDOW)]
                require(alternate!=target,"no future separation")
                follows = bool(table and table[1][1:]==alternate)
                readings.append([slot,len(bought),len(touched),raw,projected,after,potential,same_last,follows])
            flags = dict(missed=any(not r[2] for r in readings),
                         projected=any(not r[4] for r in readings),
                         raw=any(not r[3] and r[7] for r in readings),
                         never_bought=any(not r[1] for r in readings),
                         no_arm_after=any(not r[5] for r in readings),
                         no_arm=any(not r[6] for r in readings),
                         follows=any(not r[4] and r[8] for r in readings))
            count.update({k:int(v) for k,v in flags.items()})
            witnesses.append([i,name,status,d,p,readings])
        reading.cache_clear()
    print(dict(groups),dict(work),flush=True)
    seal("blind55",dict(result=ref,code=pin(HERE/"blind55.py"),
                        source=pin(HERE.parent/"learning_when_to_look"/"divisors54.py"),
                        groups=groups,witnesses=witnesses,work=work),mode)


if __name__=="__main__":
    diagnose(sys.argv[1])
