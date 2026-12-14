"""Private small physical calibration fixtures, separate from the search.

FRAME: bridge
CONSTRUCTION INPUTS: development prompts and metered readings of anonymous calibrated devices
VERIFICATION INPUTS: all trials at two different lengths, graded after the new code is selected
CARRIER: catalytic_tape
REPRO: python -B run_sensors.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change how to probe when the sensor model fails
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query
"""
from itertools import product
from evidence import check,ident
from meter import meter
from sensor_program import mask,cost,act,traced
from short_budget import controller


def earlier(n,reader,ask):
    def issue(xs,op):
        check(op==reader[14][:2],'Changed operation')
        return ask(mask(xs))
    out = controller(n,cost(n),*reader[14:17],issue,'learned')
    return mask(out) if out is not None else None


def small_device(device,support,q):
    # This function belongs to the experimental environment alone.
    contacts = [int(bool((1<<j)&q)) for j in range(6) if support>>j&1]
    return int((all if device==0 else any)(contacts))


def calibration():
    rows = []
    for k,s in product(range(2),range(1,16)):
        query,bill = meter(16,99103+k*16+s,14,lambda q,_:small_device(k,s,q))
        samples = {q:query(q,0) for q in range(1,15)}
        rows.append((k,s,samples,bill()))
    return rows


def qualify(reader,code):
    rows = []
    for n in (5,6):
        for k,s in product(range(2),range(1,1<<n)):
            for j in (0,1):
                issue,bill = meter(1<<n,99203+1000*n+256*k+2*s+j,cost(n),
                                   lambda q,_:small_device(k,s,q))
                read,log = traced(n,lambda q:issue(q,0),cost(n))
                out = act(n,code,read) if j else earlier(n,reader,read)
                if j:
                    check(out==s or (s.bit_count()>2 and out is None),'Development failure')
                rows.append((j,s,out,list(log.items()),bill()))
    tally = []
    for j in (0,1):
        runs = [r for r in rows if r[0]==j]
        tally.append([len(runs),sum(s==z for _,s,z,*_ in runs),
                      sum(z is not None and z!=s for _,s,z,*_ in runs),
                      sum(r[-1]['issued'] for r in runs)])
    check(tally[1][2]==0<tally[0][2],'No strict improvement')
    return dict(rows=ident(rows),results=tally)
