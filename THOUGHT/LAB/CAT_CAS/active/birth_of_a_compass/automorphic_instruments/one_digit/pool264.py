"""Search the registered shared schedules, retaining the failures.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pool264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from collections import Counter
from prices264 import Family,incumbent,rank,SRC,D,SCALE_PRICE,TARGET,UNIT,AXES
from peel227 import lock,need,digest,encoded,mode,save

FILES = SRC+("pool264.py","gain263.json","opt263.json")


def run():
    model = Family()
    seats = (8,16,32,64,96,128)
    log,best,choice = [],{},None
    def record(name,ids,rows):
        nonlocal choice
        bill = model.evaluate(ids,rows)
        log.append(dict(policy=name,ids=ids,hash=digest(encoded(rows)),**bill))
        if bill["passed"]:
            key = len(ids),bill["upper"],ids
            if name not in best or key<best[name]:
                best[name] = key
            if choice is None or key<choice[0]:
                choice = (key,len(log)-1,rows)
    old,w = incumbent()
    record("prior",old,w)
    need(log[0]["upper"]==61192095,"Original upper")
    for n in seats:
        ids = list(range(n))
        record("prefix",ids,model.propose(ids))
        print("Prefix",n,log[-1].get("upper"),flush=True)
    # Truncate in the old price ranking. Restore zero mass by
    # applying a single correction to each largest price.
    score = rank(old,w)
    order = sorted(range(len(old)),key=lambda i:(-score[i],old[i]))
    for n in seats:
        at = sorted(order[:n])
        ids = [old[i] for i in at]
        work = [[row[i] for i in at] for row in w]
        for u in work:
            u[max(range(n),key=lambda i:abs(u[i]))] -= sum(u)
        record("truncate",ids,work)
    ids = list(range(128))
    while len(ids)>=2:
        rows = model.propose(ids)
        record("shared",ids,rows)
        if len(ids)%20==0 or len(ids)<12:
            print("Shared",len(ids),log[-1].get("upper"),flush=True)
        score = rank(ids,rows)
        k = min(range(len(ids)),key=lambda j:(score[j],-ids[j]))
        ids = ids[:k]+ids[k+1:]
    (count,upper,ids),pos,rows = choice
    s = dict(best={k:r[:2] for k,r in best.items()},attempts=dict(Counter(t["policy"] for t in log)),
             visits=sum(t["sites"] for t in log),active_rows=len(model.bank),winner=pos,
             sites=count,upper=upper,sub128=count<128,beats_prefix=count<best.get("prefix",(309,))[0])
    print("Design",s,"times",ids,flush=True)
    return dict(summary=s,ids=ids,weights=rows,grid=D,residual_unit=SCALE_PRICE,
                solver_fallbacks=model.failures,
                unit=UNIT,axes=AXES,target=TARGET,trials=log)


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in FILES}
    save("pool264.json",encoded(dict(inputs=src,**run())),write)
