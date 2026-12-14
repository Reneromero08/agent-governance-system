"""Plot the frozen wave results and a single measured interval sweep.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 safe acquisition and collision detection for a limited observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibration of the Compass on measured Picard data
OFF-FRAME: screen possible parity conflicts on probe 7 under declared scalar bounds
"""
from fractions import Fraction
from bound235 import load
from read235 import first,UNIT
from figure241 import Page,INK,TEAL,BLUE,LINE,QUIET
from peel227 import mode,need,save

LIGHT = "DDEFE8"


def rect(p,x,y,w,h,c):
    p.region([(x,y),(x+w,y),(x+w,y+h),(x,y+h)],c)


def wave():
    grades = load("grade242.json")["results"]
    audit = load("audit242.json")
    p = Page("242   /   SPATIAL TEST","Which part of the wave gave the warning?",
             "A warning means two different pairings could fit the same reply. We checked 471,460 groups of three.",1)
    p.text(67,264,"Warnings caught",25,INK,True)
    p.text(708,264,"Flags",19,QUIET,True,1)
    panels = ("new","mixed")
    def price(k):
        def arm(g):
            if k in ("low","rest"):
                return audit["results"][g]["diagnostics"]["14"][k]
            return grades[g]["arms"][k]
        return [sum(v) for v in zip(*(arm(g)["prices"]["100" if k=="unit1+" else "1000"][:2]
                                    for g in panels))]
    for i,(key,label) in enumerate([("unit1+","Shape at height 1"),("unit14+","Shape high in the cusp"),
                                    ("amp14+","With amplitude"),("low","Lowest mode alone"),
                                    ("rest","All remaining modes")]):
        y = 333+73*i
        if i==3:
            p.line(67,y-38,707,y-38,LINE,1.4)
        cost,hits = price(key)
        p.text(67,y+6,label,19,INK,i==2)
        for k in range(30):
            rect(p,320+7*k,y-12,5,24,TEAL if k<hits else "D6DDDF")
        p.text(612,y+6,f"{hits}/30",18,TEAL if hits else QUIET,True,1)
        p.text(708,y+6,f"{cost:,}",18,INK,False,1)
    p.text(67,695,"1% budget at height 1. All other rows use 0.1% at r/14.",17,QUIET)
    p.text(67,720,"Ties count. The last two rows are follow-up tests.",17,QUIET)
    p.line(759,248,759,714,LINE,1.4)
    p.text(809,264,"Did signs help?",25,INK,True)
    p.text(809,305,"At r/14 each rule gets its own 0.1% cutoff.",18,QUIET)
    p.text(809,366,"TRIPLES",16,QUIET,True)
    p.text(1176,366,"SIGNED",16,TEAL,True,1)
    p.text(1371,366,"UNSIGNED",16,BLUE,True,1)
    for i,g in enumerate(panels):
        y = 410+i*62
        p.text(809,y,("All new","Mixed")[i],20,INK,True)
        for suffix,x,c in (("+",1176,TEAL),("|",1371,BLUE)):
            n,m,*_ = grades[g]["arms"]["amp14"+suffix]["prices"]["1000"]
            p.text(x,y,f"{m} in {n} flags",19,c,True,1)
    p.line(809,504,1372,504,LINE,1.4)
    p.text(809,555,"Signed amplitude caught all 30.",23,TEAL,True)
    p.text(809,599,"It took six more flags on the all-new group,",19)
    p.text(809,632,"so it missed one requirement of the test.",19)
    p.text(809,681,"The 30 warnings form 15 conjugate pairs.",17,QUIET)
    p.text(809,710,"The same waves appear in many triples.",17,QUIET)
    err = 100*float(audit["profiles"]["14"]["max_residual"])
    p.text(67,797,f"The lowest mode alone reproduced every high sample vector to within {err:.2f}%.",23,INK,True)
    p.text(67,844,"This test used calibrated simulated waves. The successful reading carried information about a single prime.",19,QUIET)
    return p.png()


def window():
    report = load("window242.json")
    panels = [report["panels"]["242_"+g] for g in ("new","mixed")]
    counts = [sum(r[k] for r in panels) for k in ("triples","window","full","alarms")]
    asked = sum(sum(r["actual_questions"].values()) for r in panels)
    need(counts==[471460,66,40,30] and asked==14,"Check chart text")
    cutoff = float(Fraction(load("verify_window.json")["cutoff"]))
    reader = load("bound235.json")["readers"][1]
    x = [first(r[8:10],reader,False)[0]/UNIT for r in load("gas242.json")["lifts"]]
    t = panels[0]["actions"]["33414"]["triple"]
    v = sorted(x[i] for i in t)
    p = Page("242   /   COMPASS REPLAY","The Compass needed 40 full checks",
             "Sort the first readings. Only groups close enough to be confused need a closer look.",1)
    p.text(67,265,"One real group of three",25,INK,True)
    p.text(67,307,"The shaded window starts at the first reading.",19,QUIET)
    p.text(67,339,"Its width comes from the error bounds on x, y and probe 7.",19,QUIET)
    p.text(84,450,"Prime contrast x",17,QUIET,True)
    def pos(y):
        return 84+(y-1.73)*2490
    left,right = pos(v[0]),pos(v[0]+cutoff)
    rect(p,left,415,right-left,122,LIGHT)
    p.line(left,414,left,537,TEAL,1.3)
    p.line(right,414,right,537,TEAL,1.3)
    p.line(84,484,831,484,QUIET,1.5)
    for a in range(175,204,5):
        j = pos(a/100)
        p.line(j,476,j,492,QUIET)
        p.text(j,570,format(a/100,".2f"),16,QUIET,False,.5)
    for i,a in enumerate(x):
        if 1.73<a<2.03:
            p.dot(pos(a),484,9 if i in t else 7,TEAL if i in t else "97A6AD")
    p.text((left+right)/2,400,"0.048 wide",18,TEAL,True,.5)
    p.text(70,636,"Kept",20,TEAL,True)
    p.text(148,636,"   /   ".join(format(q,".4f") for q in v),20,INK,True)
    p.text(69,685,f"The three span only {max(v)-min(v):.4f}. The full reader confirmed a warning.",18,QUIET)
    p.line(876,249,876,704,LINE,1.5)
    p.text(919,265,"Both panels",25,INK,True)
    for j,(count,label) in enumerate(zip(counts+[asked],["triples","inside the window",
                  "full checks","possible ties","actual ties"],strict=True)):
        y = 343+j*79
        if j==2:
            rect(p,910,y-44,458,64,LIGHT)
        p.text(1065,y,f"{count:,}",30,TEAL if j==2 else INK,True,1)
        p.text(1090,y-2,label,20,INK,j==2)
    usage = report["usage"]["nominal"]
    p.text(67,796,f"With a shared cache, the Compass requested {usage['scalars']:,} of {usage['available']:,} available gas readings.",23,INK,True)
    p.text(67,843,"The original experiment collected all readings. These savings come from replaying the same cases on demand.",19,QUIET)
    return p.png()


if __name__=="__main__":
    write = mode()
    save("SPATIAL242.png",wave(),write)
    save("WINDOW242.png",window(),write)
