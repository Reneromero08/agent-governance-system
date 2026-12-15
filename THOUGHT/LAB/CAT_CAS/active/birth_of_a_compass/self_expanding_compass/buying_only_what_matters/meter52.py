"""Give every buyer the same one-arm access. Replay every decision from its own purchases.

FRAME: bridge
CONSTRUCTION INPUTS: paid receipts, earlier clocks and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run52.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn new readings from earlier failures and buy only consequential signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from functools import lru_cache
from types import FunctionType
from lesson52 import require,LIMIT_PAID,vote,transform
from bridge49 import paid,read
from meter49 import policy
from meter50 import replay
from grow50 import extend,GUARD
from target52 import active,arithmetic

# Procedure, metered readings, expansion type, cap.
ARMS = dict(active=(active,"learn","learned",LIMIT_PAID),
            rollback=(extend,"old","learned",LIMIT_PAID),
            map_only=(active,"old","learned",LIMIT_PAID),
            sensor_only=(extend,"learn","learned",LIMIT_PAID),
            analytic=(arithmetic,"learn","learned",LIMIT_PAID),
            price=(arithmetic,"upper","learned",LIMIT_PAID),
            broad=(extend,"old","broad",LIMIT_PAID),
            cautious=(extend,"old","cautious",LIMIT_PAID),
            broad_sensor=(extend,"learn","broad",LIMIT_PAID),
            short=(active,"learn","short",256),
            short_parent=(extend,"old","short",256))


def matches(rules,how,s,f):
    for site,fee,r in rules:
        if s==site and (f>fee if how=="upper" else f==fee):
            return r
    return 0


def make(method,rules,level,feature,learner,params):
    controller,how,style,cap = ARMS[method]
    atoms,program = learner
    def run(schedule,terms,observe,budget,compiled,coin):
        require((budget,compiled,coin)==(cap,"compiled",0),"budget")
        return controller(schedule,terms,observe,budget,level,style,None)
    env = dict(policy.__globals__,play=run)
    scan = [] if how=="old" else (atoms if how=="upper" else rules)
    if how=="upper":
        def upper(data,edits):
            x = transform(data,edits)
            a,site,fee = data[1]
            return x or matches(scan,"upper",site-1024,fee-2048)*(2*a-33)
        env["transform"] = upper
    extra = list(rules) if how=="learn" else []
    return FunctionType(policy.__code__,env),(([*atoms,*extra],program),params,cap,feature,False,GUARD),scan


def annotate(result,method,scan,params):
    row,info,trail,last = result
    how = ARMS[method][1]
    edits = params[0][1][0][1:]
    fired = []
    for t,a,s,f,ask,v,k in trail:
        rule = matches(scan,how,s,f)
        if rule and not transform((vote(a,s),(a,1024+s,2048+f)),edits):
            require(not ask and (v,k)==(0,0),"unexpected extra comparison")
            fired.append([t,rule*(2*a-33),s,f])
    if how=="upper":
        # The raw extension is a separate price comparison per old atom.
        info["work"]["upper"] = 3*len(scan)*len(trail)
        row[2] += info["work"]["upper"]
    info["fired"] = fired
    if method=="active":
        info["witness"] = [list(r) for r in trail]
        info["last"] = last
    return row,info


def compare(jobs,book,code,rule,config,methods=tuple(ARMS)):
    @lru_cache(None)
    def request(t,a):
        return paid(jobs[t],a,book[t][3][a],book[t][2][a],code,rule)
    def sense(t,a,index):
        if index is None:
            return book[t][3][a],book[t][2][a]
        return read(request(t,a),index)
    rows,notes = {},{}
    for method in methods:
        fn,args,scan = make(method,*config)
        result = fn(*args,sense,lambda a:book[-1][2][a])
        require(replay(fn,args,result[2],result[3])==result,"not reproducible from receipts")
        rows[method],notes[method] = annotate(result,method,scan,config[-1])
    if "analytic" in methods and "active" in methods:
        require(rows["active"][:2]==rows["analytic"][:2] and
                notes["active"]["trace"]==notes["analytic"]["trace"],"dependency disagreement")
    for k in ("active","map_only"):
        control = "sensor_only" if k=="active" else "rollback"
        if k in methods and control in methods and not notes[k]["promoted"]:
            require(rows[control]==rows[k] and notes[k]["trace"]==notes[control]["trace"],
                    "unrequested search change")
    request.cache_clear()
    return dict(rows=rows,notes=notes)
