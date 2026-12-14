"""Build the sealed empirical and abstract training sets, then ask the reader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh fit244.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a rank message from ambiguous pairs and certify its cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed four-packet recorder on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from collections import Counter, defaultdict
from itertools import combinations
from math import comb
import json
import subprocess
import sys

from blind_atoms242 import complete
from bound235 import load, pins
from compass_hop import Tape
from forecast241 import H, C, B, T
from gas243 import packed, blind, census
from inspect240 import columns
from mera242 import estimate, ctx, ERR, FIRST
from peel227 import HERE, digest, encoded, need, mode, save
from screen241 import rows
from screen242 import near
from train243 import LINKS, P, hide, MODEL

CUT = 2*FIRST
WIDE = 2*(C*(ERR+2*H)+B)
FIT = "fit244.json"
PLAN = "PLAN244.md"
READER = "reader244.py"
SRC = (PLAN, READER, "fit244.py", MODEL, "train243.py", "blind_atoms242.py",
       "gas243.py", "mera242.py", "sample242.json", "compass_hop.py",
       "inspect240.py", "screen241.py", "screen242.py", "forecast240.py",
       "forecast241.py", "common236.py", "bound235.json", "bound236.json",
       "read235.py", "read236.py", "first241.json", "gas240.json", "extend240.json")


def wave(count):
    """Use only the requested prefix, retaining the orientation of every row."""
    saved = load("sample242.json")
    h = saved["heights"].index(14)
    prefix = saved["rows"][:count]
    tape = Tape(count,min(count,FIRST),WIDE//C)
    ctx.threads = 1
    with ctx.workprec(192):
        for row in prefix:
            x,radius = estimate(row,h)
            need(radius*T<ERR,"Extrapolation")
            tape.append(x)
    before = digest(tape.words)
    with tape.ordered():
        order = [(C*tape.x(i),tape.level(i)) for i in range(count)]
        need(before!=digest(tape.words) and order==sorted(order),"Inactive tape")
        signed = [0]*(2*count)
        for a,i in order:
            signed[2*i:2*i+2] = [a,-a]
    need(before==digest(tape.words),"Tape restoration")
    return signed,dict(tape=before,values=digest(encoded(signed)),rows=digest(encoded(prefix)))


def outside(t,x):
    a,b,c,d = sorted(x[i] for i in t)
    return min(c-a,d-b)>WIDE


def labels():
    model = load(MODEL)["model"]
    lookup = dict(zip(complete(model["sources"]),model["classes"],strict=True))
    return {w:lookup[hide(w)] for w in LINKS}


def word(link):
    p,u = link
    return tuple(P[u][i] for i in P[p])


def clashes(links,classes):
    bins = defaultdict(list)
    for w in sorted(links):
        bins[classes[w]].append(w)
    for group in bins.values():
        for a,b in combinations(group,2):
            need(a[1]==b[1],"Pilot association changed")
            u,v = sorted((word(a),word(b)))
            yield (u,v), all(i!=j for i,j in zip(u,v)), (a,b)


def learn(batch):
    """Pass graphs only. The worker gets no paths to the task or record labels."""
    requests = [json.dumps([len(P[0]),sorted(edges)]) for edges in batch]
    result = subprocess.run([sys.executable,"-I","-B","-S",str(HERE/READER)],
                            input="\n".join(requests)+"\n",text=True,check=True,
                            capture_output=True)
    replies = [json.loads(line) for line in result.stdout.splitlines()]
    need(len(replies)==len(batch),"Lost request")
    for graph,reply in zip(batch,replies):
        need({(P[i],P[j]) for i,j in reply["edges"]}==set(graph),"Graph mismatch")
    return replies


def examples(graph):
    return [dict(words=[P.index(a),P.index(b)],source=graph[a,b]) for a,b in sorted(graph)]


def calibrate():
    # The prefix predates Study 242. None of the later gas lists are read.
    gas = rows("mixed")
    need(len(gas)==CUT,"Boundary changed")
    data = columns(gas,(7,),False)
    x,sha = wave(FIRST)
    panel,hist = census(CUT,0,near(data))
    need(sum(hist)==comb(CUT,4),"Training census")
    classes = labels()
    graphs = {k:{} for k in ("outside","all_swaps","abstract")}
    totals = Counter()
    for t in panel:
        anon,_ = packed(data,t)
        events = set()
        for edge,moved,links in clashes(blind(anon),classes):
            if outside(t,x):
                graphs["outside"].setdefault(edge,[t,links])
                events.add("outside")
            if moved:
                graphs["all_swaps"].setdefault(edge,[t,links])
                events.add("all_swaps")
        totals.update(events)
    for edge,moved,links in clashes(LINKS,classes):
        if moved:
            graphs["abstract"].setdefault(edge,links)
    records = {}
    for (key,graph),result in zip(graphs.items(),learn(list(graphs.values())),strict=True):
        records[key] = dict(examples=examples(graph),fit=result)
        print(key,"edges",len(graph),"bits",result["bits"],"comparisons",result["reads"],
              "all one-comparison solutions",result["solutions"],"clique",result["clique"])
    print("Training nominal",sum(hist),len(panel),dict(totals))
    return dict(inputs=pins(*SRC),wave=sha,gas=digest(encoded(gas)),training_levels=FIRST,
                quartets=sum(hist),checked=len(panel),counts=dict(totals),models=records)


if __name__=="__main__":
    write = mode()
    save(FIT,encoded(calibrate()),write)
