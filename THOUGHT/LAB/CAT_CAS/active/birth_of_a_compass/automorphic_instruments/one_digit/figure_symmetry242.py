"""Visualize inferred memberships and the archived disambiguating record.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_symmetry242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover relabelings from anonymous incidence and recorder conflicts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from itertools import combinations
from bound235 import load
from figure241 import Page, INK, TEAL, BLUE, LINE, RED, PAPER, QUIET
from figure242 import rect
from peel227 import mode, save, need


def draw():
    a,s,v = map(load,("atom_model242.json","symmetry_model242.json","symmetry242.json"))
    m = a["inference"]
    blocks = [v["action"]["singled"]]+[b for b in m["blocks"] if b!=v["action"]["singled"]]
    names = sum(blocks,[])
    together = set(pair for w in a["packet"]["bags"] for c in w for pair in combinations(c,2))
    need(len(together)==25 and [m["generated"],v["action"]["preserving"]]==[216,432],
         "Different action")
    need(s["request"]["rank"]==204 and s["triple"]==[0,7,44] and not s["verdict"],"Wrong case")
    need([m["unconstrained_models"],len(m["models"]),s["rule"]["survivors"]]==[13,2,1],
         "Changed hypotheses")
    need(v["encoder"]["total"]==630 and v["panels"]["nominal"]["tie_count"]==14,"Grades")
    p = Page("242    /    DISCOVERING SYMMETRY",
             "The Compass recovered the three hidden lists",
             "The reader saw 12 ways to match nine anonymous IDs. It had to infer which IDs came from the same source.",1)
    p.text(68,258,"Which IDs appeared together?",24,INK,True)
    p.text(68,293,"Rows and columns follow the recovered order.",18,QUIET)
    x0,y0,d = 115,349,36
    for i,token in enumerate(names):
        color = TEAL if i<3 else BLUE
        x,y = x0+d*i,y0+d*i
        p.text(x+17,y0-13,str(token),16,color,True,.5)
        p.text(x0-19,y+23,str(token),16,color,True,.5)
        for j,other in enumerate(names):
            u = x0+d*j
            shade = ("E5EAE8" if i==j else ("CFEBE4" if i<3 else "D8E2F4")
                     if i//3==j//3 else "F1EEE6")
            rect(p,u,y,d-2,d-2,shade)
            if i==j:
                p.line(u+11,y+17,u+23,y+17,QUIET,1.6)
            elif tuple(sorted((token,other))) in together:
                p.dot(u+17,y+17,5,INK)
            elif i//3!=j//3:
                p.dot(u+17,y+17,6,RED)
                p.dot(u+17,y+17,3.3,PAPER)
    for i,c in enumerate((TEAL,BLUE,BLUE)):
        u,z = x0+d*i*3-1,y0+d*i*3-1
        for j in (0,108):
            p.line(u,z+j,u+108,z+j,c,2)
            p.line(u+j,z,u+j,z+108,c,2)
    p.dot(481,370,5,INK)
    p.text(499,376,"Seen together",17,INK,True)
    p.dot(481,413,6,RED)
    p.dot(481,413,3.2,PAPER)
    p.text(499,419,"Allowed, unseen",17)
    rect(p,473,448,16,16,"CFEBE4")
    p.text(499,462,"Distinct list",17,TEAL,True)
    rect(p,473,491,16,16,"D8E2F4")
    p.text(499,505,"Other two lists",17,BLUE,True)
    p.text(473,564,"The two blue lists",17,QUIET)
    p.text(473,590,"can trade places",17,QUIET)
    p.text(473,616,"without changing",17,QUIET)
    p.text(473,642,"which replies tie.",17,QUIET)
    p.text(68,711,"The shaded squares group IDs from the same source.",17,QUIET)
    p.line(683,246,683,710,LINE,1.4)
    p.text(722,258,"Which rule fits the recorder?",24,INK,True)
    p.text(722,293,"Two searches produced the same 13 candidate rules.",18,QUIET)
    rows = [("Before comparing messages",13,BLUE),
            ("After 33 comparisons in Study 241",2,BLUE),
            ("After one clear Study 240 reply",1,TEAL)]
    for i,(label,count,c) in enumerate(rows):
        y = 355+62*i
        p.text(722,y,label,18,INK,i==2)
        for k in range(13):
            rect(p,1101+k*16,y-18,12,22,c if k<count else "DFE6E6")
        p.text(1367,y,str(count),23,c,True,1)
    p.line(722,515,1368,515,LINE,1.2)
    p.text(722,562,"The deciding case was already in the lab.",21,TEAL,True)
    p.text(722,601,"For rows 0, 7 and 44, one rule predicted a collision.",18)
    p.text(722,632,"The other separated all three possible assignments.",18)
    p.text(722,680,"Only the second agreed with the saved verdict.",19,INK,True)
    p.text(68,795,"216 ways to rename entries within lists. Another 216 also exchange the two blue lists.",22,INK,True)
    p.text(68,843,"The winning rule matched all 630 assignment pairs and recovered all 14 actual ties on the same 76 numerical levels.",18,QUIET)
    return p.png()


if __name__=="__main__":
    save("SYMMETRY242.png",draw(),mode())
