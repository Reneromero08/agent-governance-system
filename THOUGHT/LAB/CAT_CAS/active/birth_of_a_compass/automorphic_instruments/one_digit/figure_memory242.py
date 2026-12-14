"""Which prior readings matter, and which information does each count include?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_memory242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 measure prior information for reliable 94-sample navigation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from bound235 import load
from figure241 import Page, INK, TEAL, BLUE, RED, LINE, QUIET, PAPER
from figure242 import rect
from peel227 import HERE,mode,save,need


def plot():
    v = load("memory242.json")
    veto = set().union(*v["blocked"])
    third = set(map(int,v["mandatory_third"]))
    mask = set(v["mask"])
    colors = [(veto,BLUE,"IDs in blocked pairs"),(third,TEAL,"IDs risky in third place"),
              (mask-veto-third,RED,"Needed later"),
              (set(range(76))-mask,"E1E7E6","Omitted from the refit")]
    need([len(s) for s,_,_ in colors]==[15,15,4,42],"Changed mask")
    need(v["capacity"]["veto"]["bits"]==74 and v["capacity"]["policy"]["bits"]==160
         and len((HERE/"compass242.prior").read_bytes())==39,"Changed storage")
    need(v["prices"]=={k:{"94":n} for k,n in (("pairs",5700),("ring",152),("renamed",152))},
         "Changed accuracy")
    p = Page("242     /     PRIOR INFORMATION","A 39-byte map kept every replay at 94 readings",
             "The first spectral run used 109 readings. The Compass built the map from that run with no extra measurements.",1)
    p.text(67,260,"Which levels rebuild the map?",24,INK,True)
    p.text(67,298,"One early reading from each of 34 known IDs sufficed.",19,QUIET)
    for i in range(76):
        color = next(c for s,c,_ in colors if i in s)
        x,y = 68+39*(i%19),346+49*(i//19)
        rect(p,x,y,35,44,color)
        p.text(x+17.5,y+28,str(i),16,PAPER if i in mask else QUIET,i in mask,.5)
    for j,(s,c,label) in enumerate(colors):
        x,y = 70+333*(j%2),582+49*(j//2)
        rect(p,x,y-16,19,19,c)
        p.text(x+31,y,str(len(s)),18,INK,True)
        p.text(x+67,y,label,18,INK)
    p.text(68,695,"Live runs still measure all 76 levels and certify every arrival.",18,QUIET)
    p.line(841,246,841,705,LINE,1.3)
    p.text(879,260,"How much must it remember?",24,INK,True)
    p.text(879,298,"Each row answers a different question.",18,QUIET)
    rows = [("74 bits","Identify the 12 blocked opening pairs","Requires a shared graph pattern.",BLUE),
            ("160 bits","Bind IDs to the full scheduling pattern","Requires the same abstract planner map.",TEAL),
            ("39 bytes","Carry the complete map, including IDs","The reader needs only the decoder.",INK)]
    for j,(value,what,limit,color) in enumerate(rows):
        y = 365+128*j
        p.text(879,y,value,26,color,True)
        p.text(879,y+32,what,18,INK,True)
        p.text(879,y+59,limit,17,QUIET)
        if j<2:
            p.line(879,y+81,1365,y+81,LINE,1)
    p.text(67,798,"All 5,700 proposals reached 94. The Compass changed the second choice in 24 cases.",22,INK,True)
    p.text(67,843,"The bit counts are exact for the stated shared patterns. The standalone map is a tested upper bound on this archive.",18,QUIET)
    return p.png()


if __name__=="__main__":
    save("MEMORY242.png",plot(),mode())
