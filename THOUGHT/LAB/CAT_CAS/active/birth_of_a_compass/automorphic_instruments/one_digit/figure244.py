"""Plot the bit threshold, the clique proof and the disjoint replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure244.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a rank message from ambiguous pairs and certify its cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed four-packet recorder on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from itertools import combinations
from bound235 import load
from figure241 import Page, TEAL, BLUE, INK, RED, LINE, QUIET, PAPER
from figure242 import rect
from fit244 import FIT, P
from grade244 import OUTPUT
from peel227 import need, save, mode

GOLD = "91620E"
PALE = "E0F0EB"


def draw():
    audit = load("audit244.json")
    online = load(OUTPUT)["online"]
    (change,) = online["changes"]
    pivot = int(change)
    first = next(t for t in online["trace"] if t["level"]==pivot)
    levels = [j//2 for j in first["first"][0]]
    values = [(42,load(FIT)["models"]["all_swaps"]["fit"]["symbol_min"])]
    values += [(q["level"],q["minimum"]) for q in online["trace"]]
    fit = online["final"]
    need(levels==[14,16,27,53] and values==[(i,2 if i<53 else 4) for i in range(42,76)],
         "Different price history")
    need(fit["reads"]==[[0,1],[1,2]] and len(fit["clique"])==4,"Different code")
    need(audit["checks"]["nominal"]["fit"]["truth_only"]["bits"]==1,"Sender check")
    p = Page("244    /    THE COST OF A GUARANTEE",
             "One extra bit worked until level 53",
             "To rule out every double swap, the recorder needed four symbols once levels 14, 16, 27 and 53 appeared together.",1)
    p.text(68,260,"What the evidence required",24,INK,True)
    p.text(68,295,"Minimum number of extra symbols for a fixed recorder",18,QUIET)
    sx = lambda i:131+(i-42)*16.1
    sy = lambda n:592-(n-2)*103
    for m in (2,3,4):
        y = sy(m)
        p.text(102,y+6,str(m),18,INK,True,1)
        p.line(sx(42),y,sx(75),y,LINE,1.5)
    for i in (42,47,53,60,67,75):
        p.text(sx(i),630,str(i),17,RED if i==pivot else QUIET,i==pivot,.5)
    p.line(sx(pivot),346,sx(pivot),606,RED,1.5,(4,5))
    for i,m in values:
        u,v = sx(i),sy(m)
        c = TEAL if m==4 else BLUE
        if i==pivot:
            p.line(u,sy(2),u,v,RED,3)
        if i!=75:
            p.line(u,v,sx(i+1),v,c,3.5)
        p.dot(u,v,3.5,c)
    p.dot(sx(pivot),sy(4),8,RED)
    p.text(sx(pivot)+20,352,"Four symbols",20,TEAL,True)
    p.text(sx(pivot)+20,426,"2 extra bits",18,INK)
    p.text(131,548,"Two symbols",19,BLUE,True)
    p.text(131,573,"1 extra bit",17,INK)
    p.text(sx(pivot)+20,526,"The new cases rule out",17,RED,True)
    p.text(sx(pivot)+20,552,"every binary code.",17,RED,True)
    p.text(392,682,"Latest level ID included in calibration",18,QUIET,False,.5)
    p.line(713,246,713,709,LINE,1.5)
    p.text(757,260,"Why two bits became necessary",24,INK,True)
    p.text(757,295,"A line means the rank patterns need different replies.",18,QUIET)
    corners = [(894,397),(1231,397),(894,597),(1231,597)]
    for i,j in combinations(range(4),2):
        a,b = fit["clique"][i],fit["clique"][j]
        need([a,b] in fit["edges"],"Incomplete clique")
        p.line(*corners[i],*corners[j],"79969E",2.7)
    for (x,y),k,col in zip(corners,fit["clique"],(BLUE,GOLD,TEAL,RED),strict=True):
        v = P[k]
        digits = "".join(str(i) for i in v)
        bits = "".join(str(int(v[a]<v[b])) for a,b in fit["reads"])
        need(int(bits[::-1],2)==fit["code"][k],"Pattern mismatch")
        rect(p,x-66,y-38,132,76,PAPER)
        p.text(x,y-4,digits,25,INK,True,.5)
        p.text(x,y+26,"sends "+bits,19,col,True,.5)
    p.text(1061,681,"Each pattern conflicts with all three others.",18,INK,True,.5)
    p.text(1061,709,"Ranks start at 0. Conflicts can occur in different readings.",16,QUIET,False,.5)
    p.text(68,796,"The upgrade was triggered by what else could have been sent.",24,INK,True)
    p.text(68,841,"Checking only the actual replies left a one-bit solution. The second bit removes every double swap seen across the 76 levels.",18,QUIET)
    return p.png()


def transfer():
    data = load(OUTPUT)["evaluations"]["nominal"]["panels"]
    early = load(FIT)["models"]["outside"]["fit"]
    ablate = load("audit244.json")["checks"]["nominal"]
    late = data["late"]
    need(late["grades"]["base"]["actual"]["total"]==64 and early["reads"]==[[0,1]],"Case")
    p = Page("244    /    LEARNING THE FIRST BIT",
             "Two of six comparisons resolved every actual tie",
             "The Compass used 43 levels to choose a bit. It then tested that choice on 720,720 quartets from 33 held-out levels.",1)
    p.text(68,258,"Which positions should it compare?",23,INK,True)
    p.text(68,292,"For each pair, ask whether the first pilot rank is lower.",18,QUIET)
    p.text(68,350,"Positions",17,QUIET,True)
    p.text(298,350,"Training conflicts split",17,QUIET,True,.5)
    p.text(591,350,"Actual ties resolved",17,QUIET,True,.5)
    p.line(68,368,734,368,LINE,1.4)
    errors = {tuple(pair):n for pair,n in early["comparison_failures"]}
    total = len(early["edges"])
    for n,(pair,stats) in enumerate(late["controls"]):
        y = 403+51*n
        i,j = pair
        success = 64-stats["actual"]["total"]
        chosen = pair==early["reads"][0]
        good = pair in early["solutions"]
        if good:
            rect(p,68,y-26,664,42,PALE)
        p.text(82,y+1,f"{i+1} and {j+1}",18,TEAL if good else INK,True)
        p.text(295,y+1,f"{total-errors[i,j]} / {total}",18,TEAL if good else QUIET,True,.5)
        rect(p,458,y-14,157,15,"DEE4E2")
        if success:
            rect(p,458,y-14,157*success/64,15,TEAL)
        p.text(710,y+1,f"{success} / 64",18,TEAL if good else QUIET,True,1)
        if chosen:
            p.dot(193,y-6,4,TEAL)
    p.line(777,242,777,707,LINE,1.5)
    p.text(819,258,"What transferred?",23,INK,True)
    p.text(819,293,"Both signs of a level stayed on the same side.",18,QUIET)
    p.text(819,370,"64 of 64",41,TEAL,True)
    p.text(819,408,"actual ties resolved by the chosen comparison",18,INK)
    p.text(819,470,"56 of 64",29,BLUE,True)
    p.text(819,504,"used four distinct physical levels.",18)
    need(ablate["late_distinct_ids"]==14 and ablate["new_edges"]==[],"Different transfer")
    p.text(819,558,"14 sets of four levels",26,INK,True)
    p.text(819,593,"remain after grouping the 56 by level ID.",18)
    p.text(819,655,"The same two rank conflicts recurred.",19,INK,True)
    p.text(819,686,"All 33 levels were withheld from fitting.",17,QUIET)
    p.text(68,796,"The Compass chose positions 1 and 2 before seeing the held-out answers.",22,INK,True)
    p.text(68,841,"The chosen bit cleared all double swaps on this panel. Other possible replies still allowed three-way rotations in 114 quartets.",18,QUIET)
    return p.png()


if __name__=="__main__":
    write = mode()
    save("RANK244.png",draw(),write)
    save("SELECT244.png",transfer(),write)
