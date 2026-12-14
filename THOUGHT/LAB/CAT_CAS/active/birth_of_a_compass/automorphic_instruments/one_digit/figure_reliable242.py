"""Compare the cost distribution and the effect of identity-linked memory.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_reliable242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test the cost of island recovery without selecting a winning start
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from bound235 import load
from figure241 import Page, INK, TEAL, BLUE, RED, PAPER, LINE, QUIET
from figure242 import rect
from peel227 import mode,need,save


def plot():
    result = load("reliable242.json")
    data = result["arms"]
    control = load("uniform242.json")["panels"]["original"]
    need(result["calibration"]["samples"]==76 and data["pairs"]["hits"]==5676 and
         result["flexible"]["pairs"]["hits"]==5700,"Changed result")
    p = Page("242     /     ORDER AND MEMORY","94 readings from every start after calibration",
             "One coarse pass costs 76 readings. Each replay then certifies all 76 arrivals using 94 fresh wave readings.",1)
    p.text(67,258,"Without prior information",24,INK,True)
    p.text(67,295,"Share of runs finished within each wave budget",18,QUIET)
    x = lambda k:133+(k-94)*19.2
    y = lambda fraction:612-250*fraction
    for percentage in (0,25,50,75,100):
        h = y(percentage/100)
        p.line(x(94),h,x(124),h,LINE,1)
        p.text(114,h+6,str(percentage)+"%",16,QUIET,False,1)
    for value in range(94,125,5):
        p.text(x(value),643,str(value),17,INK,value==94,.5)
    p.text(421,678,"Wave readings",17,QUIET,True,.5)
    for v,label,c,px in [(control,"Uniform shuffle",BLUE,96),
                         (data["cold"],"Island-size rule",RED,405)]:
        series = bytes.fromhex(v["costs"])
        p.line(px,329,px+30,329,c,3)
        p.text(px+42,335,label,17,c,True)
        prev = y(0)
        for value in range(94,125):
            h = y(sum(k<=value for k in series)/len(series))
            if value>94:
                p.line(x(value-1),prev,x(value),prev,c,2.6)
            p.line(x(value),prev,x(value),h,c,2.6)
            if value==v["median"]:
                p.dot(x(value),h,7,PAPER)
                p.dot(x(value),h,4.5,c)
            prev = h
    p.line(768,244,768,703,LINE,1.25)
    p.text(811,258,"Which runs reached 94?",24,INK,True)
    p.text(811,295,"Same archive, same intermediate accuracy",18,QUIET)
    for j,(a,label) in enumerate([(812,"Reader"),(1166,"Hits / runs"),(1316,"Median")]):
        p.text(a,348,label,17,QUIET,True,0 if j==0 else .5)
    rect(p,800,597,570,58,"DFEFE8")
    table = [(control,"Uniform shuffle",BLUE),
             (data["cold"],"Island-size rule",RED),
             (data["cold_close"],"Tighter triple first",INK),
             (data["planned"],"Learned order only",INK),
             (data["planned_close"],"Order + tighter triple",TEAL)]
    for j,(row,label,c) in enumerate(table):
        h = 365+58*j
        p.line(801,h,1371,h,LINE,1)
        p.text(812,h+36,label,18,c,j in (0,1,4))
        p.text(1166,h+36,f"{row['hits']} / {row['trials']:,}",18,c,True,.5)
        p.text(1316,h+36,str(int(row["median"])),18,c,True,.5)
    p.text(811,697,"152 cases cover all starts and both directions.",17,QUIET)
    p.text(67,798,"With the first two levels fixed, 5,676 of 5,700 openings reached 94.",24,INK,True)
    p.text(67,844,"When the Compass could postpone the second level before reading it, all 5,700 proposals reached 94 on this archive.",18,TEAL,True)
    return p.png()


if __name__=="__main__":
    save("RELIABLE242.png",plot(),mode())
