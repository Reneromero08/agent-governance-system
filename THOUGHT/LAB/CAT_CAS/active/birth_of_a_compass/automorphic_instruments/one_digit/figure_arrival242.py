"""Plot the price of keeping most of the spectral order intact.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_arrival242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 schedule arrivals and certify all probe 7 islands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from arrival242 import REPAIRS, repair
from bound235 import load
from figure241 import Page, INK, TEAL, BLUE, RED, PAPER, LINE, QUIET
from peel227 import save, mode, need


def plot():
    v = load("arrival242.json")
    costs = v["certificate"]["lower"]
    for k,cost in enumerate(costs):
        run = v["runs"][f"delay_{k}_0"]
        need(run["price"]==cost and [t[0] for t in run["log"]]==list(repair(76,k)),
             "Delay witness changed")
    need(costs==[109,104,99,95,94] and v["certificate"]["fixed_old"]==98,
         "Frontier changed")
    test = v["controls"]["feedback"]
    need(test["hits"]==[[19,1]] and test["trials"]==152 and test["median"]==104,
         "Feedback sweep changed")
    p = Page("242     /     ARRIVAL ORDER","Four delays save all 15 extra wave samples",
             "The Compass certifies the map after each of 76 arrivals. The other 72 levels stay in spectral order.",1)
    p.text(67,258,"Minimum cost for each move budget",24,INK,True)
    p.text(68,295,"Wave samples, including the first reading of each level",18,QUIET)
    p.text(828,258,"One optimal schedule",24,INK,True)
    p.text(829,295,"Add these delays in order. IDs start at zero.",18,QUIET)
    p.line(781,248,781,699,LINE,1.2)
    x = lambda i:118+144*i
    y = lambda v:612-(v-94)*16.5
    for tick in (109,104,99,94):
        p.line(x(0)-31,y(tick),x(4)+32,y(tick),
               TEAL if tick==94 else LINE,1.2,(6,5) if tick==94 else ())
    for i,value in enumerate(costs):
        if i:
            p.line(x(i-1),y(costs[i-1]),x(i),y(value),BLUE,3.6)
    for i,value in enumerate(costs):
        c = RED if i==0 else TEAL if i==4 else BLUE
        p.dot(x(i),y(value),11,PAPER)
        p.dot(x(i),y(value),7.5,c)
        p.text(x(i),y(value)-21,str(value),24,c,True,.5)
        p.text(x(i),650,str(i),20,INK,True,.5)
    p.text(408,696,"Levels moved out of spectral order",19,INK,False,.5)
    for x0,label in zip((889,1074,1270),("DELAY ID","UNTIL AFTER ID","SAVED")):
        p.text(x0,353,label,16,QUIET,True,.5)
    p.line(829,371,1367,371,LINE,1.2)
    for j,(i,after) in enumerate(REPAIRS):
        y0 = 415+62*j
        p.text(889,y0,str(i),23,INK,True,.5)
        p.text(1074,y0,str(after),23,INK,False,.5)
        p.text(1270,y0,str(costs[j]-costs[j+1]),23,TEAL,True,.5)
        p.line(829,y0+18,1367,y0+18,LINE,1)
    p.text(829,667,"If IDs 0 through 42 must arrive first, in order,",19,INK)
    p.text(829,697,"the best schedule costs 98 samples in total.",19,INK,True)
    p.text(67,796,"The live rule hit 94 in 1 of 152 starts and directions. Its median was 104.",23,INK,True)
    p.text(67,842,"These minima apply to this archive and sensor model. We selected and scored the schedules on the same 76 levels.",18,QUIET)
    return p.png()


if __name__=="__main__":
    save("ARRIVAL242.png",plot(),mode())
