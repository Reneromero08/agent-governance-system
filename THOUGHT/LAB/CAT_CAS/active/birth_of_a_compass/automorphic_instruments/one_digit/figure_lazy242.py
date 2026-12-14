"""Plot the charged sample budgets and a real merger in the replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_lazy242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover islands of possible probe 7 conflicts without ordering the estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from collections import Counter
from bound235 import load
from figure241 import Page, INK, LINE, PAPER, TEAL, BLUE, QUIET, RED
from figure242 import rect
from peel227 import need, mode, save


def plot():
    v = load("lazy242.json")
    s = load("stream242.json")
    x = load("mera242.json")["x_ticks"]
    cold = v["forecasts"]["cold"]
    history = s["chronological"]["log"]
    bridge, = [e for e in history if e["old_groups_touched"]>=2]
    seed = bridge["arrival"]
    label = {}
    for row in history[:seed]:
        g = tuple(row["group"])
        for i in g:
            label[i] = g
    before = {label[i] for i in bridge["group"] if i!=seed}
    left,right = sorted(before,key=lambda g:min(x[i] for i in g))
    need((seed,len(left),len(right),bridge["reads"],bridge["prior_reread"])==(64,4,3,1,0),
         "Different bridge")
    p = Page("242     /     STREAMING COMPASS","One new wave joined two islands",
             "On arrival 65, the Compass used one new sample and six saved intervals. It took no new readings of older waves.",1)
    def point(i):
        return 312+1010*(x[i]/1e12-1.02)/.28
    def group(ids,y,color):
        ends = list(map(point,ids))
        p.line(min(ends),y,max(ends),y,color,4)
        for u in ends:
            p.dot(u,y,10.5,PAPER)
            p.dot(u,y,7.5,color)
    p.text(67,252,"The eight affected levels, positioned by prime contrast",22,INK,True)
    p.text(68,335,"After 64 arrivals",20,QUIET,True)
    p.text(68,437,"After 65 arrivals",20,QUIET,True)
    for i in left+right:
        p.line(point(i),336,point(i),418,LINE,1.5,(4,4))
    for ids,c in ((left,BLUE),(right,TEAL)):
        group(ids,328,c)
        p.text(sum(map(point,ids))/len(ids),300,f"{len(ids)} levels",18,c,True,.5)
    group(bridge["group"],430,INK)
    q = point(seed)
    p.line(q,361,q,414,RED,2)
    p.dot(q,430,12,PAPER)
    p.dot(q,430,9.5,RED)
    p.text(q,349,"New level",18,RED,True,.5)
    p.text(q,477,"One island of 8",19,INK,True,.5)
    for j in (min(left,key=x.__getitem__),max(right,key=x.__getitem__)):
        p.text(point(j),475,f"x = {x[j]/1e12:.4f}",16,QUIET,False,.5)
    p.line(67,505,1371,505,LINE,1.2)
    p.text(67,550,"Wave samples used for the same final partition",22,INK,True)
    rows = [("Four per level",len(x)*4,"899CA5","Previous sorted walk"),
            ("On demand",int(cold["all_tours"][1]),TEAL,"Median across 76 starts"),
            ("Streaming",s["cases"]["chronological"]["total"],BLUE,"Checked after every arrival")]
    for j,(label,n,c,note) in enumerate(rows):
        y = 595+53*j
        p.text(67,y+6,label,19,INK,True)
        rect(p,300,y-10,608,20,"E5EAE8")
        rect(p,300,y-10,n*2,20,c)
        p.text(986,y+7,str(n),21,INK,True,1)
        p.text(1030,y+6,note,18,QUIET)
    need(Counter(cold["base"]["depths"])[4]==2,"Different number of full records")
    p.text(66,796,"The unsorted walk needed all four samples on just 2 of 76 levels.",24,INK,True)
    p.text(66,844,"Each full walk still touched every level. All 10 islands and 13 isolated levels matched the archived graph.",19,QUIET)
    return p.png()


if __name__=="__main__":
    save("LAZY242.png",plot(),mode())
