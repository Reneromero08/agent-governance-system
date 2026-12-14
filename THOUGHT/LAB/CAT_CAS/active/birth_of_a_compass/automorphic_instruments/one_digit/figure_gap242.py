"""Show a two-row ambiguity and the price of requiring intermediate answers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_gap242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 bound the scalar cost of recovering all probe 7 islands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from bound235 import load
from figure241 import Page,INK,TEAL,BLUE,PAPER,RED,LINE,QUIET
from figure242 import rect
from check_gap242 import read_rows
from partial242 import Archive, WIDTH
from peel227 import mode,need,save


def plot():
    v = load("gap242.json")
    p = load("gap_witness242.json")
    with Archive() as a:
        rows = read_rows(a)
    ex = next(t for t in p["final"] if t["ids"]==[59,75])
    base = [rows[j].x for j in ex["ids"]]
    other = [rows[j].project(next(q for m,q,c in ex[k] if m==1))
             for j,k in zip(ex["ids"],("left","right"))]
    cases = [("Archived readings",*base),("Change A only",other[0],base[1]),
             ("Change B only",base[0],other[1]),("Change both",*other)]
    need(all(a<rows[54].x<b for _,a,b in cases),"Third site moved")
    need([b-a<=WIDTH for _,a,b in cases]==[False,False,False,True],"Different example")
    g = Page("242     /     SAMPLE BUDGET","Why the Compass needs 94 samples",
             "All 76 starts recovered the same 10 islands and 13 isolated levels. Only two levels needed all four readings.",1)
    g.text(66,254,"Two levels can change the map together",25,INK,True)
    g.text(67,293,"A and B keep their first samples. Only unread values change. A third level stays between them.",19,QUIET)
    def x(n):
        return 348+(n-.086)*78000
    cut = x(WIDTH/1e12)
    rect(g,348,351,cut-348,210,"E3F0EA")
    g.line(cut,345,cut,565,TEAL,1.9,(4,4))
    g.text(cut,333,"Cutoff  0.0883005",17,TEAL,True,.5)
    g.text(1100,333,"Contrast gap",17,QUIET,True,1)
    g.text(1163,333,"Islands",17,QUIET,True)
    for j,(title,a,b) in enumerate(cases):
        s = (b-a)/1e12
        y = 375+54*j
        c = BLUE if b-a>WIDTH else TEAL
        g.text(67,y+6,title,19,INK,j==3)
        g.line(349,y,958,y,"CBD6D6",1)
        g.dot(x(s),y,10,PAPER)
        g.dot(x(s),y,7,c)
        g.text(1101,y+6,f"{s:.6f}",19,INK,j==3,1)
        g.text(1163,y+6,"Separate" if b-a>WIDTH else "Merge",19,c,True)
    g.line(67,594,1371,594,LINE,1.2)
    end = v["bounds"]["final"]["lower_bound"]
    stream = v["bounds"]["extra"]["lower_bound"]
    need((end,stream)==(94,109),"Budget drift")
    for j,(color,label,value,description) in enumerate([
            (BLUE,"TOUCH EACH LEVEL","76","One sample per level"),
            (TEAL,"RESOLVE FIVE PAIRS","+18","Needed for the final map"),
            (RED,"ANSWER AT EVERY ARRIVAL","+15","For this arrival order")]):
        u = 68+448*j
        g.text(u,636,label,17,color,True)
        g.text(u,699,value,34,color,True)
        g.text(u+98,696,description,18,INK)
    g.text(66,797,"94 samples for the final map. 109 for every map along the way.",25,INK,True)
    g.text(67,843,"Both costs are exact for this archive under the stated error model. A and B are level IDs 59 and 75.",18,QUIET)
    return g.png()


if __name__=="__main__":
    save("GAP242.png",plot(),mode())
