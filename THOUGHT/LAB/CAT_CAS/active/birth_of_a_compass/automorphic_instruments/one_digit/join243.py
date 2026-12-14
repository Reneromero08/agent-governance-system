"""Check candidate collisions by joining shared packets across moving x rows.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh join243.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover disconnected ambiguity in anonymous four-row records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: calibrate a recorder on archived waves, holding all quartet outcomes back
"""
from collections import Counter
from itertools import combinations, product
from blind_atoms242 import complete
from bound235 import load, pins
from common236 import feasible, overlap
from forecast243 import STUDY, FIRST
from gas243 import census, packed, reference, ranked, motion, hall, I, assignment, P
from inspect240 import columns
from peel227 import mode, save, need, encoded, digest
from read235 import reverse
from screen242 import near, source
from train243 import LINKS, hide, message
from witness243 import assemble


def action():
    learned = load(STUDY)["model"]
    group = dict(zip(complete(learned["sources"]),learned["classes"],strict=True))
    labels = {w:group[hide(w)] for w in LINKS}
    cycles = {}
    for a in LINKS:
        if a==(0,0) or labels[a]!=labels[0,0]:
            continue
        need(a[1]==0,"Changed packet association")
        p = P[a[0]]
        inverse = tuple(p.index(i) for i in I)
        cycles[min(p,inverse)] = 1 if any(p[i]==i for i in I) else 2
    return labels,cycles


def compatibility(readings):
    # The low and high nibbles give possible paired rows for each sign.
    paired,x,y,z = readings
    orientations = paired+[(reverse(a),reverse(b)) for a,b in paired]
    packets = [{} for i in I]
    for i,j,k in product(I,repeat=3):
        if not feasible(x[i],y[j],z[k]):
            continue
        mask = 0
        for l,(a,b) in enumerate(orientations):
            v,w = overlap(a,x[i]),overlap(b,y[j])
            if v[0]<=v[1] and w[0]<=w[1] and feasible(v,w,z[k]):
                mask |= 1<<l
        if mask:
            packets[i][j,k] = mask
    return packets


def matching(masks):
    return hall(*(m&15 for m in masks)) or hall(*(m>>4 for m in masks))


def coupled(readings,labels,cycles):
    """The anonymous solver only receives sorted lists. Each edge i -> r
    of a learned movement must use the same (y,pilot) tuple in both worlds.
    Keep the entire packet identity until the last disjointness check.
    """
    packets = compatibility(readings)
    found = set()
    for perm,kind in cycles.items():
        # Reject a movement with any unsupported edge before branching.
        domains = [[(j,k,(1<<j)|(16<<k),v,packets[r][j,k])
                    for (j,k),v in packets[i].items() if (j,k) in packets[r]]
                   for i,r in enumerate(perm)]
        if not all(domains):
            continue
        for pieces in product(*domains):
            if pieces[0][2]|pieces[1][2]|pieces[2][2]|pieces[3][2]!=255:
                continue
            js,ks,_,left,right = zip(*pieces)
            if matching(left) and matching(right):
                # Row order in the second matching is immaterial to Hall.
                a = assignment(js,ks)
                other = [perm.index(i) for i in I]
                b = assignment([js[i] for i in other],[ks[i] for i in other])
                need(labels[a]==labels[b] and a!=b,"Action changed the message")
                found.add((kind,labels[a]))
    return found


def explain(data,t,bit):
    # Sources are revealed only after the anonymous answer. Inspect every
    # witness, since a nonlocal example need not imply nonlocality is forced.
    options = set()
    for a,b in combinations(sorted(reference(data,t)),2):
        if message(a)!=message(b):
            continue
        edges = motion(a,b)
        if len(edges)!=(3 if bit==1 else 2):
            continue
        def outside(i,j):
            return i!=j and tuple(sorted((i,j))) not in edges
        p,u = map(P.__getitem__,a)
        y = any(outside(i,p[i]) for i in I)
        z = any(outside(i,u[p[i]]) for i in I)
        options.add(("y" if y else "")+("z" if z else "") or "neither")
    need(options,"No explanatory witness")
    return "/".join(sorted(options))


def run(write):
    labels,cycles = action()
    gas,_ = source("mixed")
    result = {}
    for tag,stress in (("nominal",False),("stress",True)):
        data = columns(gas,(7,),stress)
        local,_,_ = assemble(data)
        candidates,_ = census(len(gas),FIRST,near(data))
        flags = {k:{} for k in local}
        for t in candidates:
            anonymous,orders = packed(data,t)
            answers = coupled(anonymous,labels,cycles)
            sender = labels[ranked((0,0),t,orders)]
            for kind,label in answers:
                for task in ("possible","sent") if sender==label else ("possible",):
                    flags[task][t] = flags[task].get(t,0)|kind
        graded = load("grade243.json")[tag]["scores"]
        records = {}
        for task,hits in flags.items():
            signature = digest(encoded(sorted(hits.items())))
            need(signature==graded[task]["hash"],"Changed census")
            missing = [(t,b,explain(data,t,b)) for t,mask in hits.items() for b in (1,2)
                       if mask&b and not local[task].get(t,0)&b]
            stats = sorted(Counter(c for _,_,c in missing).items())
            records[task] = dict(hash=signature,total=len(hits),missing_local=missing,
                                 crossing_counts=stats)
            print(tag,task,len(hits),stats,flush=True)
        result[tag] = records
    inputs = pins("join243.py","witness243.py","gas243.py","grade243.json",
                  "screen242.py","inspect240.py","common236.py",STUDY)
    save("join243.json",encoded(dict(inputs=inputs,actions=sorted(cycles.items()),**result)),write)


if __name__=="__main__":
    run(mode())
