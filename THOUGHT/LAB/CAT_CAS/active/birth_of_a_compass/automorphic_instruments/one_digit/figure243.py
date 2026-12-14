"""Show one four-level witness and its four physically feasible assignments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure243.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover disconnected ambiguity in anonymous four-row records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: calibrate a recorder on archived waves, holding all quartet outcomes back
"""
from bound235 import load
from figure241 import Page, INK, TEAL, BLUE, QUIET, RED, LINE
from figure242 import rect
from forecast243 import FROZEN
from hop242 import wave_tape
from forecast241 import T
from peel227 import mode, save, need, digest


def draw():
    g = load("grade243.json")["nominal"]["scores"]["sent"]
    f = load(FROZEN)
    e = load("witness243.json")["nominal"]["example"]
    _,tape = wave_tape()
    with tape.ordered():
        values = {tape.level(i):tape.x(i)/T for i in range(tape.n)}
    need(digest(tape.words)==f["tape_sha256"],"Changed wave tape")
    need(e["nontrivial_islands"]==[1,9] and e["levels"]==[12,23,44,46] and
         e["estimates"]==[values[i] for i in e["levels"]],"Unexpected example")
    need([g["all"]["total"],g["local_misses"],g["type_misses"]]==[4677,2385,0],"Rates")
    width = f["screens"]["possible"]["templates"][1][0][1]/f["scale"]
    p = Page("243    /    FOUR PACKETS","Two distant swaps can hide each other",
             "The recorder checks whether the number of swaps is even or odd. All four assignments here keep the same pilot order.",1)
    p.text(68,258,"Where the four waves sit",24,INK,True)
    p.text(68,293,"Prime contrast x for all 76 levels, with the other 72 in gray.",18,QUIET)
    spread = lambda v:94+153*v
    left,right = max(e["estimates"][:2]),min(e["estimates"][2:])
    h,k = spread(left),spread(right)
    p.text((h+k)/2,339,f'{e["gap"]:.5f} apart',21,INK,True,.5)
    p.line(h,356,k,356,QUIET,1.4)
    for x in (h,k):
        p.line(x,348,x,382,QUIET,1.4)
    p.line(spread(0),400,spread(4),400,INK,1.5)
    for i,v in values.items():
        if i not in e["levels"]:
            p.line(spread(v),388,spread(v),411,"AEBFBE",2.4)
    for i in range(5):
        u = spread(i)
        p.line(u,397,u,408,INK,1.3)
        p.text(u,434,str(i),17,QUIET,False,.5)
    for j,color in enumerate((TEAL,BLUE)):
        levels = sorted(e["levels"][2*j:2*j+2],key=values.get)
        lo,hi = [values[i] for i in levels]
        mid = (lo+hi)/2
        cx = spread(mid)
        rect(p,cx-5,381,10,36,color)
        p.line(cx-6,451,cx-129,489,LINE,1.5)
        p.line(cx+6,451,cx+129,489,LINE,1.5)
        p.text(cx,518,"Island "+str(e["nontrivial_islands"][j]),21,color,True,.5)
        p.line(cx-136,568,cx+136,568,LINE,2)
        x0,x1 = cx-4100*(hi-lo),cx+4100*(hi-lo)
        p.line(x0,568,x1,568,color,3)
        for x,i in zip((x0,x1),levels):
            p.text(x,552,"ID "+str(i),17,INK,True,.5)
            p.dot(x,568,7,color)
            p.text(x,601,f"{values[i]:.5f}",17,INK,False,.5)
        p.text(cx,643,f"Gap of {hi-lo:.5f}",18,color,True,.5)
    p.text(68,699,f'The gap is {e["gap"]/width:.1f} times the widest local cutoff ({width:.5f}).',18,INK,True)
    p.line(753,244,753,704,LINE,1.4)
    p.text(795,258,"What the recorder sees",24,INK,True)
    p.text(795,293,"Crossed lines mean that the two labels swap.",18,QUIET)
    for x,label in [(872,"Island 1"),(1022,"Island 9"),(1150,"Parity"),(1287,"Reply")]:
        p.text(x,357,label,18,QUIET,True,.5)
    p.line(796,376,1370,376,LINE,1.2)
    for r,world in enumerate(sorted(e["worlds"],key=lambda w:(w["swaps"][1],w["swaps"][0]))):
        y = 414+75*r
        same = world["same"]
        need(world["message"]==[int(not same),0],"Different message")
        if same:
            rect(p,796,y-32,574,64,"E1F0E9")
        for cx,c,s in zip((872,1022),(TEAL,BLUE),world["swaps"]):
            for offset in (-14,14):
                v = y-offset if s else y+offset
                p.line(cx-32,y+offset,cx+32,v,c,3)
                p.dot(cx-32,y+offset,4.8,c)
                p.dot(cx+32,v,4.8,c)
        p.text(1150,y+6,"Even" if same else "Odd",18,INK,False,.5)
        p.text(1287,y+6,"Original" if same else "Changed",18,TEAL if same else RED,True,.5)
    p.text(795,699,"Swapping both pairs restores the original reply.",18,TEAL,True)
    p.text(68,795,"A search for close triples would miss 2,385 of the 4,677 actual ties.",24,INK,True)
    p.text(68,841,"The frozen wave screen kept 38,982 of 19,250,495 signed quartets and caught every actual tie in the nominal replay.",18,QUIET)
    return p.png()


if __name__=="__main__":
    save("FOUR243.png",draw(),mode())
