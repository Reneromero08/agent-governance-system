"""Replay raw requests and the released downstream adjustment on the fresh rank-five software installation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use failed price predictions to extend the reader's diagnostic language under a two-question allowance
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees under an aggregate price interface
"""
from audit_extension import boolean
from learn_probes import check
from verify_frames import Truth
from decision_tasks import outputs,request
from measure_decisions import moves
from continuation_device import ident


def translated(bits,s):
    value = 0
    while bits:
        low = bits&-bits
        value |= 1<<((low.bit_length()-1)^(2*s))
        bits ^= low
    return value


def deploy(meter,offer,actions,pin):
    r = meter.r
    seed = offer["seed"]
    check(r==5 and seed==938050000+r,"Source drift")
    # Origin (x=5,y=3), world zero, both wirings, first task.
    # If no unanimous price can be issued retain the old frame
    # and still audit the device without credit for a repair.
    origin = 5+(3<<r)
    chosen = actions[origin][0]
    adjustment = 0 if chosen is None else chosen[0]
    s = origin^adjustment
    panel = Truth(offer["spec"],r,seed)
    panel.sample = [0]
    # Identify physical continuation labels by fresh spanning
    # input tests, independently of the request's truth table.
    labels = request(seed,offer["spec"],-1)
    observed = panel.labels(labels)
    key = {code:w for w,code in enumerate(outputs(offer["spec"],labels))}
    check(len(key)==panel.n and [key[v] for v in observed]==list(range(panel.n)),
          "Invalid physical continuation labels")
    f = int(offer["tasks"][0][1],16)
    toggled = sum(1<<(2*j+(1^(f>>key[v]&1))) for j,v in enumerate(observed))
    transfers = moves(offer["follow"],pin,seed)
    ports = offer["follow"]["choices"]["release"]
    truth = [x["won"] for x in transfers["reports"]]
    nodes = meter.tree["nodes"]
    seen = set()
    stack = [(0,panel.full,True)]
    paid = served = stopped = 0
    while stack:
        i,live,continuing = stack.pop()
        check(i not in seen,"Duplicate branch")
        seen.add(i)
        nd = nodes[i]
        check(translated(int(nd["family"],16),s)==live,"Bad physical translation")
        if continuing and (live&toggled in (0,live)):
            route = int(bool(live&toggled))
            choices = ports[1<<route]
            check(all(a>=0 and y[a^route] for a,y in zip(choices,truth,strict=True)),
                  "Incorrect matched action")
            served += live.bit_count()
            stopped += 1
            continuing = False
        if "act" not in nd:
            check(live.bit_count()==1 and not continuing,"Incomplete tree")
            continue
        d,a,b,t = nd["act"]
        act = [d,a^(s%panel.s),b^(s//panel.s),t]
        codes = panel.replies(act)
        if continuing:
            paid += live.bit_count()
            if live&3:
                panel.measure(act,0,pin)
        for child,code in zip(nd["next"],codes,strict=True):
            cell = live&code
            check(bool(cell)==(child is not None),"Lost physical branch")
            if cell:
                stack.append((child,cell,continuing))
    check(served==2*panel.n and len(seen)==len(nodes) and paid==meter.read(f)[s],
          "Different deployment cost")
    if chosen is not None:
        check(chosen[1]+meter.reference==paid==min(meter.read(f)),"Incorrect forecast")
    return dict(seed=seed,origin=origin,chosen=chosen,served=served,stops=stopped,
                paid=paid,transfers=transfers,receipts=panel.evidence(),
                identity=ident([labels,observed]))


def verify(meter,block,offer,selected,pin):
    r = meter.r
    origin = 5+(3<<r)
    nodes = block["graphs"]["active"]["nodes"]
    i = 0
    unadjusted = []
    while "request" in nodes[i]:
        node = nodes[i]
        task = boolean(r,node["request"])
        draw = deploy(meter,dict(offer,tasks=[["probe",hex(task)]]),{origin:[None]},pin)
        value,rem = divmod(draw["paid"]-meter.reference,4)
        i = dict(node["children"])[value]
        check(not rem and origin in nodes[i]["live"],"Physical observation disagrees")
        unadjusted.append(draw)
    release = deploy(meter,offer,selected,pin)
    return dict(unadjusted=unadjusted,downstream=release,terminal=nodes[i]["live"])
