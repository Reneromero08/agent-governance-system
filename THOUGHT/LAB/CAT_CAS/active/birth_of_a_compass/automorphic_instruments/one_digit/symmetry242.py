"""Blind archive transfer. Infer the wave axis before restoring any physical names.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh symmetry242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover relabelings from anonymous incidence and recorder conflicts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from collections import Counter, defaultdict
from itertools import combinations
import subprocess
import sys

from archive_rule242 import FINAL, alternatives, symmetries
from blind_atoms242 import automorphisms
from mask_atoms242 import KEY, MODEL, anonymize, names
from bound235 import load, pins
from peel227 import need, mode, save, encoded, digest


def blocks(local,worlds,edges):
    actions = symmetries(edges,automorphisms(worlds))
    parts = [frozenset(row) for row in local["blocks"]]
    pointwise = sum(all(frozenset(m[x] for x in s)==s for s in parts) for m in actions)
    singled = [s for s in parts if all(frozenset(m[x] for x in s)==s for m in actions)]
    need(len(singled)==1,"No distinguished list")
    return singled[0],dict(preserving=len(actions),fixed_lists=pointwise,
                           exchanging_lists=len(actions)-pointwise,singled=sorted(singled[0]))


def limits(worlds,edges,single):
    """The existing interval model is supplied. Only incidences tell us which
    atoms to use for the x reports and which two make up a packet.
    """
    from forecast241 import C,H,B
    from mera242 import ERR
    from rivals242 import routes, price

    def cells(world):
        out = {}
        for cell in world:
            i, = single.intersection(cell)
            out[i] = tuple(sorted(set(cell)-single))
        return out

    packets = [cells(w) for w in worlds]
    def expression(pair,origin):
        g = defaultdict(dict)
        def link(u,v,d):
            g[u][v] = g[v][u] = d
        for r in set(pair)|{origin}:
            for i,p in packets[r].items():
                v = ("value",r,i)
                link(v,("report",i),(0,1,0))
                link(v,("packet",p),(0,0,1))
                if r==origin:
                    link(v,("wave",i),(1,0,0))
        costs = {i:routes(g,("wave",i)) for i in single}
        return tuple(price((costs[i]["wave",j],),(C*ERR,C*H,B))
                     for i,j in combinations(sorted(single),2))

    templates = defaultdict(set)
    counts = Counter()
    for origin in range(len(worlds)):
        for pair in edges:
            a,b = pair
            def order(i):
                return set(packets[i].values())
            need(order(a)==order(b),"No common packet order")
            if origin in pair or tuple(sorted((a,origin))) in edges:
                key = "sent"
            elif order(origin)==order(a):
                key = "same_order"
            else:
                key = "changed_order"
            counts[key] += 1
            templates[key].add(expression(pair,origin))
    return {k:sorted(v) for k,v in templates.items()},dict(counts)


def wave_screen(templates):
    from discover242 import waves, mirrors
    from forecast241 import C
    costs = {k:max(map(max,v)) for k,v in templates.items()}
    signed,upper,stats = waves(costs)
    keep = {"point":upper["point"]}
    for key,rows in templates.items():
        keep[key] = set()
        for t in upper[key]:
            gaps = [C*abs(signed[i]-signed[j]) for i,j in combinations(t,2)]
            if any(all(a<=b for a,b in zip(gaps,row,strict=True)) for row in rows):
                keep[key].add(t)
    stats["pairwise"] = {k:2*mirrors(keep[k]) for k in templates}
    stats["templates"] = templates
    stats["ticks_sha256"] = digest(encoded(signed))
    return signed,costs,keep,stats


def translate(worlds,code):
    from rivals242 import LINKS
    indices = {anonymize(link,code):link for link in LINKS}
    return [indices[t] for t in worlds]


def decode(records,code):
    return {tuple(sorted((code[i],code[j]))) for i,j in records}


def compare(rule,bank):
    """Compare predictions for different targets on recorded supports only."""
    warnings,actual = [],[]
    for key,d in bank.items():
        candidates = sorted((p,u) for p,us in d["links"] for u, in us)
        live = [p for p in combinations(candidates,2) if p in rule and p[0][0]!=p[1][0]]
        sender = d["p"],d["sent"][0]
        if bool(live)!=("split" in d["failures"]):
            warnings.append(key)
        if any(sender in p for p in live)!=("split" in d["misses"]):
            actual.append(key)
    return dict(records=len(bank),warning_errors=len(warnings),sender_errors=len(actual),
                examples=[warnings[:2],actual[:2]])


def grade_rule(worlds,local,edges,axis):
    from rivals242 import PAIRS, partition
    from proof_rivals242 import symbol
    code = names(KEY)
    need(axis==frozenset(code[:3]),"Wrong distinguished source")
    decoded = translate(worlds,code)
    learned = decode(edges,decoded)
    target = {p for p in PAIRS if symbol(p[0])==symbol(p[1])}
    need(learned==target,"Encoder disagrees")
    groups = partition(learned)
    classes = {w:i for i,group in enumerate(groups) for w in group}
    control = decode(local["all_maps_closure"],decoded)
    raw = decode(local["all_maps_raw"],decoded)
    need(learned<raw<control,"All-maps control failed")
    # Explicit check that the more permissive rule is a real alternative code.
    # Use an independent inversion count for the parity of each of the lists.
    from itertools import permutations
    order = tuple(permutations(range(3)))
    def alternative(w):
        return tuple(sum(a>b for a,b in combinations(order[i],2))%2 for i in w)
    need(control=={p for p in PAIRS if alternative(p[0])==alternative(p[1])},"Rival code")
    bank = load("extend240.json")["records"]["single"]["ambiguous"]
    records = load("screen242.json")["results"]
    warnings = {(name,idx):entry["report"] for name in ("mixed","new")
                for idx,entry in records[name]["details"].items()}
    tests = {key:dict(old=compare(rule,bank),later_warnings=compare(rule,warnings))
             for key,rule in (("chosen",learned),("all",control))}
    for test in tests["chosen"].values():
        need(test["warning_errors"]==test["sender_errors"]==0,"Transfer failed")
    query = decode([local["policy"]["query"]],decoded).pop()
    need(query in control-target,"Active question failed to separate")
    return classes,dict(total=len(PAIRS),collisions=len(target),groups=len(groups),
                        raw_extra=len(raw-target),closed_extra=len(control-target),
                        unused_query=query,checks=tests)


def run(write):
    subprocess.run([sys.executable,"-B","archive_rule242.py","--check"],check=True)
    trained = load(MODEL)
    worlds,_ = alternatives(trained["packet"])
    local = trained["inference"]
    edges = set(map(tuple,load(FINAL)["rule"]["selected"]))
    axis,action = blocks(local,worlds,edges)
    templates,counts = limits(worlds,edges,axis)
    signed,costs,keep,screens = wave_screen(templates)
    print("Discovered",action,counts,screens["pairwise"],flush=True)
    # The encoder and the physical key are used here only for scoring.
    classes,encoder = grade_rule(worlds,local,edges,axis)
    from discover242 import grade,adversaries
    from replay_window import SRC
    from band_audit242 import REFERENCES
    print(encoder,flush=True)
    grades = {}
    for stress in (False,True):
        row = grade(stress,classes,costs,keep)
        grades["stress" if stress else "nominal"] = row
        print("stress",stress,row["selected"],row["warning_count"],row["tie_count"],flush=True)
    examples = adversaries(signed,keep,classes)
    altered = load("contrast_cases242.json")
    for r in altered["synthetic_only"]:
        need(tuple(sorted(r["order"])) in keep["changed_order"]-keep["same_order"],"Swap lost")
    # Compare to the earlier, hand-symmetrized procedure after scoring.
    baseline = load("discover242.json")
    need(screens["templates"]=={k:list(map(tuple,v)) for k,v in altered["check"]["templates"].items()}
         and screens["pairwise"]==altered["check"]["counts"] and
         screens["ticks_sha256"]==baseline["signed_ticks_sha256"] and
         encoded(grades)==encoded(baseline["grades"]),"Reference disagreement")
    files = (*SRC,MODEL,FINAL,"symmetry242.py","archive_rule242.py","largest_group242.py",
             "mask_atoms242.py","blind_atoms242.py","proof_rivals242.py","discover242.py",
             "discover242.json","contrast_cases242.json","bound235.py","rivals242.py",
             "compass_lazy.py","mera242.py","mera242.json","screen242.py","screen241.py",
             "forecast242.py","forecast241.py","forecast240.py","match240.py","adversary241.py",
             "SPATIAL_PLAN242.md","inspect240.py","band_audit242.py",*(f+".json" for f in REFERENCES))
    result = dict(inputs=pins(*files),action=action,relative=counts,encoder=encoder,
                  screens=screens,panels=grades,witnesses=examples,swaps=len(altered["synthetic_only"]))
    save("symmetry242.json",encoded(result),write)


if __name__=="__main__":
    run(mode())
