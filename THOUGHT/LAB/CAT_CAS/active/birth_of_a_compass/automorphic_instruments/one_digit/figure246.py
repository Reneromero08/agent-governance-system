"""Draw the blind combination witness and the learned decision chain.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure246.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover influential assumptions from anonymous intervention results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from audit246 import AUDIT
from bound235 import load
from figure241 import Page,TEAL,BLUE,RED,INK,QUIET,LINE,PAPER
from figure242 import rect
from grade246 import OUT
from law246 import RESULT
from learn246 import FILE
from peel227 import need,save,mode
from train245 import C,T

GREEN = "DFF0E9"
GREY = "E8E9E5"
ROSE = "F7E6DF"
NAMES = ("None","X","Y","X + Y","P","X + P","Y + P","X + Y + P")


def witness():
    report = load(RESULT)
    d = load(FILE)["sessions"]["silent14"]
    audit = load(AUDIT)["sessions"]["silent14"]["sweep"]["3"]
    ex = report["witness"]
    prices = [n/(C*T) for n in report["limits"]]
    gap = ex["critical"]/T
    need(sorted(ex["levels"])==[5,32,34,35] and audit["cases"]==2184 and
         audit["last_witness"]==[10,14,16],"Changed hidden case")
    p = Page("246    /    BLIND INTERVENTIONS",
             "No single change worked. Two pairs did.",
             "On levels 5, 32, 34 and 35, the Compass could try any group of buttons. Each reply said only whether the warning cleared.",1)
    p.text(67,254,"Which uncertainties have to disappear?",23,INK,True)
    p.text(67,293,"A warning remains when the cutoff reaches the critical gap.",17,QUIET)
    start = 251
    sx = lambda x:start+8160*x
    p.text(69,342,"REMOVED",15,QUIET,True)
    p.text(738,342,"CUTOFF",15,QUIET,True,1)
    p.text(882,342,"WARNING",15,QUIET,True,1)
    p.text(sx(gap),337,"Gap %.5f"%gap,16,INK,True,.5)
    for j,k in enumerate([0,1,2,4,3,5,6,7]):
        y = 380+j*43
        if j in (1,4,7):
            p.line(68,y-21,879,y-21,LINE,1)
        active = ex["edges"][k]>0
        need(active==(prices[k]>=gap),"Wrong outcome")
        col = RED if active else TEAL
        p.text(69,y+6,NAMES[k],18,INK,k in (3,5))
        rect(p,start,y-6,sx(.048)-start,12,GREY)
        rect(p,start,y-6,sx(prices[k])-start,12,col)
        p.dot(sx(prices[k]),y,4.5,col)
        p.text(742,y+6,"%.5f"%prices[k],17,INK,False,1)
        p.text(882,y+6,"Remains" if active else "Clears",17,col,True,1)
    p.line(sx(gap),350,sx(gap),699,INK,1.7,(5,4))
    p.line(914,243,914,710,LINE,1.5)
    p.text(947,254,"14 anonymous buttons",23,INK,True)
    p.text(947,292,"Three changed the outcome in a group.",17,QUIET)
    for i,k in enumerate(d["layout"]):
        x,y = 970+(i%7)*60,348+(i//7)*59
        active = i in d["actions"]
        p.dot(x,y,22,TEAL if active else GREY)
        p.text(x,y+6,str(i+1),17,PAPER if active else QUIET,True,.5)
    for j,(idx,name) in enumerate(((4,"X   First contrast"),(5,"Y   Second contrast"),(6,"P   Pilot reading"))):
        y = 482+36*j
        p.text(950,y,"Button %d"%(d["layout"].index(idx)+1),17,TEAL,True)
        p.text(1076,y,name,17,INK)
    p.line(947,582,1372,582,LINE,1.2)
    p.text(947,634,"2,184 / 2,184",37,TEAL,True)
    p.text(947,668,"wirings with all active buttons found",18,INK,True)
    p.text(947,703,"10 to 16 replies to see all three effects",17,QUIET)
    p.text(67,797,"The first contrast was necessary in both successful pairs.",24,TEAL,True)
    p.text(67,840,"Removing X with Y or P cleared the warning. Removing Y and P together left all 12 possible rank conflicts intact.",19)
    return p.png()


def policy():
    report = load(RESULT)
    grade = load(OUT)["tags"]["nominal"]["interventions"]["results"]["all"]
    results = report["cases"]["nominal"]["panels"]["all"]
    combos = report["order"][1:]
    records = []
    for family,n in grade["patterns"]:
        win = [any(t&m==t for t in family) for m in combos]
        records.append((win,n))
    records.sort(reverse=True)
    need(all(win==[j>=i for j in range(7)] for i,(win,n) in enumerate(records)),"Order lost")
    p = Page("246    /    THE SEVEN RESPONSE PATTERNS",
             "Two questions find a minimum-size solution",
             "After calibration, the Compass used the same order of interventions on 27,101 warnings across the 76 levels.",1)
    p.text(68,256,"What clears each kind of warning?",23,INK,True)
    p.text(68,296,"Remove the indicated error allowances. The columns are ordered by their effect.",17,QUIET)
    p.text(68,362,"QUARTETS",15,QUIET,True)
    for j,m in enumerate(combos):
        p.text(237+j*93,362,NAMES[m].replace(" ",""),17,INK,True,.5)
    for i,(win,n) in enumerate(records):
        y = 404+43*i
        p.text(155,y+6,f"{n:,}",19,INK,True,1)
        for j,on in enumerate(win):
            x = 237+j*93
            rect(p,x-43,y-19,86,38,TEAL if on else GREY)
            if on:
                p.line(x-7,y,x-2,y+5,PAPER,2.8)
                p.line(x-2,y+5,x+7,y-6,PAPER,2.8)
            else:
                p.line(x-5,y,x+5,y,"939FA3",2)
    p.text(68,718,"X = first contrast     Y = second contrast     P = pilot     Green = warning cleared",17,QUIET)
    p.line(889,243,889,716,LINE,1.5)
    p.text(929,256,"The learned policy",23,INK,True)
    p.text(929,296,"Each test starts from the original readings.",17,QUIET)
    need(grade["minimum"]=={"1":24058,"2":2923,"3":120} and results["choose"]==30144,"Wrong cost")
    for j,(label,line,n,col) in enumerate([("1    Remove X","Clears with X alone",24058,TEAL),
                                          ("2    If needed, remove X + P","Need two removals",2923,BLUE),
                                          ("If both tests fail","Need all three",120,RED)]):
        y = 360+j*126
        p.text(929,y,label,21,col,True)
        p.text(929,y+48,f"{n:,}",29,INK,True)
        p.text(1370,y+46,line,17,INK,False,1)
        if j<2:
            p.line(929,y+79,1370,y+79,LINE,1.2)
    p.text(67,796,"30,144 one-bit replies found a minimum-size solution for every warning.",23,TEAL,True)
    p.text(67,840,"Three questions suffice to recover every minimal option. This policy assumes the calibrated order of error contributions.",18)
    return p.png()


if __name__=="__main__":
    write = mode()
    save("BLIND246.png",witness(),write)
    save("CHAIN246.png",policy(),write)
