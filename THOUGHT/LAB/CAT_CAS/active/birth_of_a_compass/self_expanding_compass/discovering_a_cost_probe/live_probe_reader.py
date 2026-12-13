"""Execute a sealed probe graph with integer-only calibration and explicit rejection of unknown replies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize probes that distinguish response costs invisible to every affine request
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software planners with a hidden change of origin and an aggregate purchase counter
"""
def run(graph,delta,weight,read):
    base = read([])
    first = read([(0,0,0)])
    if first-base!=delta:
        return None
    i = 0
    while True:
        node = graph["nodes"][i]
        if "request" not in node:
            return dict(index=i,possibilities=node["live"],base=base)
        count,rem = divmod(read(node["request"])-base,weight)
        i = dict(node["children"]).get(count)
        if rem or i is None:
            return None


def release(saved,choices):
    if saved is None:
        return None
    offers = dict(choices)[saved["index"]]
    return [None if q is None else [q[0],q[1]+saved["base"]] for q in offers]
