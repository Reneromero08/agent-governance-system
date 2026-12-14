"""Search over cursor programs and predict their physical row visits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose a storage failure and reconstruct a search schedule using the inherited joining rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite memory scheduling in a binary observation language
"""
from itertools import product
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREV = HERE.parent/"joining_partial_answers"
sys.path.insert(0,str(PREV))
from forge import LIMIT,SLOTS,check,combine,apply,cost,coverage,represent,shells,random_case
from plan_search import choose,execute
from development import circuit

# Each cursor instruction chooses a starting point, a quantity or an update.
def cursor(policy,x,y,s):
    size,advance,start,span = policy
    p = q = 0
    while p<x:
        size0 = (1,(s+1)//2,s,s if x-p>=s else 0)[size]
        n = min(size0,x-p)
        if n==0:
            return
        j = (q,0,p,max(0,q-1))[start]
        m = min((y,n,s,max(1,y-1))[span],max(0,y-j))
        yield p,n,j,m
        following = (p+n,p+1,p+n+1,x)[advance]
        if following<p+n:
            # A non-seekable input stream cannot step backwards.
            return
        p,q = following,j+m


def inspect(policy,x,y,s):
    visited = set()
    calls = 0
    for i,n,j,m in cursor(policy,x,y,s):
        calls += n+m
        visited.update(product(range(i,i+n),range(j,j+m)))
    absent = next((list(p) for p in product(range(x),range(y)) if p not in visited),None)
    return calls,absent


def predict(law,x,y,s):
    count,expression = law
    q,r = divmod(x,s)
    n = (q,q+1,q+int(r>0),x,s,r,max(1,q))[count]
    return (x+y,x*n+y,x+y*n,(x+y)*n,n*y,x*y,n+x+y,max(x,y)*n)[expression]


def learn(trace):
    # The case and its solution are deliberately absent from the interface.
    check(set(trace)=={"limit","slots","larger","dimensions","normal","expanded","zero"}
          and not trace["normal"] and trace["expanded"]
          and not trace["zero"] and trace["larger"]>trace["slots"],"No storage effect")
    options = list(product(range(4),repeat=4))
    failures = {}
    ledgers = {p:[] for p in options}
    examples = list(product(range(1,9),range(1,7),range(1,6)))
    attempts = visits = 0
    for dims in examples:
        keep = []
        for rule in options:
            calls,absent = inspect(rule,*dims)
            visits += calls
            attempts += 1
            if absent:
                failures[str(rule)] = [list(dims),absent]
            else:
                ledgers[rule].append(calls)
                keep.append(rule)
        options = keep
    best = min(sum(ledgers[p]) for p in options)
    fastest = [p for p in options if sum(ledgers[p])==best]
    check(len(fastest)==1,"Cursor ambiguity")
    policy, = fastest
    laws = list(product(range(7),range(8)))
    history = []
    fits = 0
    for dims,actual in zip(examples,ledgers[policy],strict=True):
        fits += len(laws)
        next_laws = [law for law in laws if predict(law,*dims)==actual]
        if len(laws)!=len(next_laws):
            history.append([list(dims),actual,len(next_laws)])
        laws = next_laws
    check(len(laws)==1,"Cost ambiguity")
    # Test all surviving and eliminated cursor obligations on unseen sizes.
    extra = 0
    for x,y,s in product((9,11,17,25),(3,7,13),(1,2,4,7,9,20,31)):
        calls,absent = inspect(policy,x,y,s)
        check(absent is None and predict(laws[0],x,y,s)==calls,"Failed extrapolation")
        extra += calls
    return dict(code=list(policy+laws[0]),attempts=attempts,visits=visits,
                admissible=[list(p)+[sum(ledgers[p])] for p in options],
                counterexamples=failures,fit=history,tests=fits,extra=extra)


def diagnose(expr,period,models,join):
    trials = []
    for i in range(30):
        # A feasible short solution is withheld by the generator.
        x,_ = circuit(24260777+i,100+i,43+i%7,2+i%4)
        recipe = represent(x,expr,period)
        trace = dict(limit=LIMIT,slots=SLOTS,larger=LIMIT,dimensions=recipe.dimensions)
        bills = {}
        for field,s in (("normal",SLOTS),("expanded",LIMIT),("zero",0)):
            plan = choose(recipe,models,join,"learned",0,LIMIT,s)
            row = execute(recipe,plan,join,LIMIT,s)
            trace[field] = bool(row["mask"])
            bills[field] = [row["visits"],row["peak"],plan["reach"]]
        trials.append([trace,bills])
        if not trace["normal"] and trace["expanded"] and not trace["zero"]:
            return x,trace,trials
    raise ValueError("No diagnosed memory contrast")
