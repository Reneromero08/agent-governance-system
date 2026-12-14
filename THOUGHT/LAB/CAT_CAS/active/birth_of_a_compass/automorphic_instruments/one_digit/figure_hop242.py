"""Link neighboring spectral levels to the islands found by the Compass.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_hop242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover islands of possible probe 7 conflicts by local queries
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from bound235 import load
from figure241 import Page, INK, LINE, PAPER, TEAL, BLUE, QUIET, RED
from figure242 import rect
from peel227 import need, save, mode


def plot():
    v = load("hop242.json")
    seeds = [row["seed"] for row in load("sample242.json")["rows"]]
    walk = v["route"]
    order = [i for g in walk["groups"] for i in g["ids"]]
    events = v["gas"]["nominal"]["events"]
    selected = {seeds.index(s):result["events"][0]["lo"] for s,result in v["targets"].items()}
    colors = dict(zip(selected,[BLUE, "95511F", "86519B", TEAL],strict=True))
    need(len(set(selected.values()))==4 and len(events)==10, "Different islands")
    need(len(seeds)==76 and walk["cuts"]==75 and walk["targeted"]==[1,8,14], "Different tour")
    p = Page("242     /     ISLAND HOPPING","Ten islands, found one boundary at a time",
             "The Compass sorted 76 levels by a prime contrast estimated from the waves. It checked 75 boundaries.",1)

    def x(i):
        return 251+14.70*i

    def path(i,j,c,width):
        p.color(c)
        p.g.set_line_width(width)
        p.g.move_to(x(i),316)
        bend = {a+1:-42, a+2:42}.get(i,0)
        p.g.curve_to(x(i),404+bend,x(j),423+bend,x(j),510)
        p.g.stroke()

    a,b = min(selected),max(selected)
    p.text(x((a+b)/2),260,"Four neighbors in the band 43 \u2264 r < 44",21,INK,True,.5)
    p.line(x(a)-10,280,x(b)+10,280,QUIET,1.4)
    for u in (x(a)-10,x(b)+10):
        p.line(u,280,u,291,QUIET,1.4)
    p.text(68,322,"Spectral order",19,INK,True)
    p.text(68,517,"Contrast order",19,INK,True)
    p.text(68,420,"Same levels",17,QUIET)
    p.text(68,445,"in a new order",17,QUIET)
    for i in selected:
        path(i,order.index(i),PAPER,9)
        path(i,order.index(i),colors[i],3.6)
    for i,j in enumerate(order):
        p.dot(x(i),316,6.3 if i in selected else 4.2,colors.get(i,"ABC0C6"))
        p.dot(x(i),510,3.8,"9CACB2")
    p.line(66,580,1371,580,LINE,1.4)
    for y,label in ((563,"Island"),(623,"Levels"),(673,"Warnings")):
        p.text(68,y,label,19,QUIET,True)
    for num,event in enumerate(events,1):
        i,j = event["lo"],event["hi"]
        center = x((i+j)/2)
        col = next((colors[k] for k in selected if selected[k]==i),QUIET)
        tint = "DCEAE5" if num%2 else "DCE5F0"
        rect(p,x(i)-5.5,496,x(j)-x(i)+11,28,tint)
        for z in range(i,j+1):
            if order[z] in selected:
                p.dot(x(z),510,8.5,PAPER)
                p.dot(x(z),510,6.4,colors[order[z]])
            else:
                p.dot(x(z),510,4.1,INK)
        p.text(center,563,str(num),19,col,True,.5)
        p.text(center,623,str(j-i+1),22,INK,True,.5)
        w = event["warnings"]
        p.text(center,673,str(w),22,RED if w else "86999F",bool(w),.5)
    p.text(68,719,"Shaded groups share possible conflicts. The 13 gray dots outside them needed no gas readings.",18,QUIET)
    p.text(66,798,"The four neighbors landed on four different islands.",26,INK,True)
    p.text(66,844,"After sorting, finding a single group took a median of 8 boundary checks across all 76 starts. The most it took was 14.",19,QUIET)
    return p.png()


if __name__=="__main__":
    save("HOP242.png",plot(),mode())
