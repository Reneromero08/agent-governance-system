"""Draw the pairwise wave screens with measured and synthetic cases separated.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_discover242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer the geometry of packet collisions from a failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from bound235 import load
from figure241 import Page, INK, TEAL, BLUE, RED, LINE, QUIET, PAPER
from peel227 import need, mode, save, digest, encoded


def plot():
    d,v,m = map(load,("discover242.json","contrast_cases242.json","mera242.json"))
    x = [s*z for z in m["x_ticks"] for s in (1,-1)]
    need(digest(encoded(x))==d["signed_ticks_sha256"],"Different wave series")
    pred = d["predictions"]
    nominal = d["grades"]["nominal"]
    limit = {k:1e3*n/pred["denominator"] for k,n in pred["thresholds"].items()}
    a,b,c = (limit[k] for k in ("sent","same_order","changed_order"))
    counts = v["check"]["counts"]
    needed = ("sent","same_order","changed_order")
    need(0<a<b<c and [counts[k] for k in needed]==[122,198,312],"Screens")
    need(len(m["guard"])==312 and len(v["synthetic_only"])==4 and
         d["adversaries"]["count"]==28 and nominal["warning_count"]==30 and
         nominal["tie_count"]==14,"Changed cases")
    ochre = "99590D"
    p = Page("242    /    LEARNING FROM A COLLISION",
             "One collision led the Compass to three limits",
             "Each dot is a triple of wave estimates. Its two gaps tell us which kinds of ambiguity we can rule out.",1)
    p.text(68,261,"Two gaps in prime contrast",24,INK,True)
    p.text(68,296,"Second gap",16,QUIET)
    def xy(s,t):
        return 113+5.37*s,665-4.04*t
    def polygon(points,shade,accent):
        q = [xy(i,j) for i,j in points]
        p.region(q,shade)
        for start,end in zip(q[1:],q[2:]):
            p.line(*start,*end,accent,2.4)
    polygon([(0,0),(0,c),(c,0)],"DDE5F4",BLUE)
    polygon([(0,0),(0,a),(b-a,a),(a,b-a),(a,0)],"F8E7C8",ochre)
    polygon([(0,0),(0,a),(a,0)],"D4EBE5",TEAL)
    for z in (0,20,40,60,80):
        u,w = xy(z,z)
        p.line(u,665,u,301,"C1CECD",.9)
        p.line(113,w,596,w,"C1CECD",.9)
        p.text(u,689,f"{z/1000:.2f}",15,QUIET,False,.5)
        p.text(98,w+6,f"{z/1000:.2f}",15,QUIET,False,1)
    p.text(600,721,"First gap",16,QUIET,False,1)
    p.text(115,721,"After sorting the three estimates",16,QUIET)
    def loc(t):
        l,m,h = sorted(x[i] for i in t)
        return xy((m-l)*1e3/v["unit"],(h-m)*1e3/v["unit"])
    def diamond(u,w):
        p.region([(u,w-7),(u+7,w),(u,w+7),(u-7,w)],RED)
    for t in m["guard"]:
        p.dot(*loc(t),2.1,"90A4B1")
    for t in nominal["warnings"]:
        p.dot(*loc(t),4.6,TEAL)
    for r in m["audit"]["counterexamples"]:
        p.dot(*loc(r["triple"]),4.8,ochre)
        p.dot(*loc(r["triple"]),2.0,PAPER)
    for row in v["synthetic_only"]:
        diamond(*loc(row["order"]))
    p.line(642,245,642,710,LINE,1.2)
    p.text(684,261,"Which message could tie?",24,INK,True)
    p.text(684,301,"Each region includes the smaller ones. Outside it, a tie is ruled out.",18,QUIET)
    for text,u,align in (("QUESTION",684,0),("MAX SPREAD",1190,1),("KEPT",1367,1)):
        p.text(u,352,text,16,QUIET,True,align)
    rows = [("The message actually sent",TEAL),("Any with the true pilot order",ochre),
            ("Any message at all",BLUE)]
    for i,(key,(title,color)) in enumerate(zip(needed,rows,strict=True)):
        y = 400+58*i
        p.line(685,y-7,708,y-7,color,5)
        p.text(724,y,title,19,INK,True)
        p.text(1190,y,f"{limit[key]/1000:.7f}",19,color,True,1)
        p.text(1367,y,str(counts[key]),21,color,True,1)
    p.line(683,548,1368,548,LINE,1.3)
    p.text(684,586,"What the highlighted points mean",20,INK,True)
    p.dot(697,619,5.5,TEAL)
    p.text(720,626,"30 recorded warnings, including 14 actual ties",18)
    p.dot(697,658,6.5,ochre)
    p.dot(697,658,2.8,PAPER)
    p.text(720,664,"28 saved counterexamples with the true pilot order",18)
    diamond(697,697)
    p.text(720,703,"4 simulated warnings with a changed pilot order",18)
    p.text(68,796,"The middle rule also limits each individual gap to 0.0600005. That removes 32 extra triples.",21,INK,True)
    p.text(68,841,"76 numerical levels, 471,460 signed triples. Reflections count twice. The screens assume wave error at most 0.006.",18,QUIET)
    return p.png()


if __name__=="__main__":
    save("DISCOVER242.png",plot(),mode())
