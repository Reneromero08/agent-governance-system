"""Show the rank-one order census and the frozen policy test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot291.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn relative invariants before seeing any collisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: fixed catalogue with synthetic calibration and spatial intervals
"""
from collections import Counter
from io import BytesIO
from itertools import combinations, permutations
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw
from audit291 import geometry
from design282 import check
from plot284 import font
from propose291 import catalog


def draw():
    panels = json.loads(Path("grade291.json").read_bytes())["panels"]
    proof = json.loads(Path("audit291.json").read_bytes())
    mu = catalog()
    hist = Counter(geometry(tuple(x-y for x,y in zip(a,b)))[0:2] for a,b in combinations(mu,2))
    check(len(hist)==36 and sum(hist.values())==2850,"census")
    bg,ink,gray,teal,blue,light = "#faf9f3","#112b40","#475d6c","#006c60","#315c89","#dfebe9"
    im = Image.new("RGB",(2400,1930),bg)
    d = ImageDraw.Draw(im)
    def txt(x,y,s,n=16,b=False,color=ink,anchor="lm"):
        d.text((2*x,2*y),s,font=font(n,b),fill=color,anchor=anchor)
    def line(y):
        d.line((88,2*y,2312,2*y),fill="#b2c4c7",width=3)
    txt(44,35,"PRIMON    /    STUDY 291                                     76 LEVELS    /    2,850 GAS CONTRASTS",15,True,teal)
    txt(44,85,"The waves realize all 36 possible orderings",34,True)
    txt(44,132,"Each cell counts pairs with the same cross signs and the same ranking of contrast magnitudes.",18,False,gray)
    txt(44,165,"A split cell needs one more bit. Does the product of the extremes exceed the middle squared?",18,False,gray)
    txt(46,218,"Cross signs",16,True)
    txt(46,242,"5\u00d713, 5\u00d717, 13\u00d717",14,False,gray)
    for c,p in enumerate(permutations(range(3))):
        x = 277+159*c
        txt(x,227,"  <  ".join(str((5,13,17)[k]) for k in p),16,True,ink,"mm")
        for r,s in enumerate(sorted({k[0][0] for k in hist},reverse=True)):
            y = 275+r*48
            if c==0:
                txt(49,y,"    ".join("+" if k>0 else "\u2212" for k in s),21,True)
            for bend in (-1,0,1):
                n = hist[((s,p),bend)]
                if n:
                    u = x+38*bend
                    w = 36 if bend else 74
                    d.rounded_rectangle((2*(u-w),2*(y-21),2*(u+w),2*(y+21)),radius=9,
                                        fill={-1:blue,0:light,1:teal}[bend])
                    txt(u,y,str(n),17,True,"white" if bend else ink,"mm")
    txt(46,467,"Blue    below",16,True,blue)
    txt(246,467,"Green    above",16,True,teal)
    txt(460,467,"Pale    opposite signs settle the comparison",16,False,gray)
    line(502)
    txt(44,542,"The sealed bit for primary 47 compares covariance 5\u00d713 with variance 17",24,True)
    for j,w in enumerate(proof["witness"]):
        x = 45+375*j
        txt(x,592,f"Secondary {w['b']}",18,True)
        a,b = w["ratio"]
        txt(x,628,f"Gas ratio   {a/b:.3f}",17,False,gray)
        txt(x,666,f"Spatial word   {w['mask']}  /  {w['bit']}",20,True,teal)
    line(704)
    txt(44,747,"New 97 to 3 mixtures    /    mean wrong candidates remaining",23,True)
    for j,title in enumerate(("Panel","Flags alone","Best fixed","Balance only","Compass","One-bit floor")):
        x = (46,330,530,745,913,1150)[j]
        txt(x,800,title,17,True,gray,"rm" if j else "lm")
        for r,p in enumerate(panels[2:]):
            u = p["summary"]
            vals = (0,u["bare"],u["arms"]["fixed"],u["arms"]["balance"],u["ordered"],u["floor"])
            txt(x,840+39*r,f"{vals[j]/u['n']:.3f}" if j else "AB"[r],20,j==4,
                teal if j==4 else ink,"rm" if j else "lm")
    txt(44,932,"1,260 cases per panel. The registered gain of 0.05 over simple balancing failed in both.",17,False,gray)
    out = BytesIO()
    im.save(out,format="PNG")
    return out.getvalue()


if __name__=="__main__":
    raw = draw()
    path = Path("ORDER291.png")
    if sys.argv[1:]==["--write"]:
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes()==raw,"image")
