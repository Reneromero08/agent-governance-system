"""Plot the quotient plane and spatial order support census.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot292.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover the calibration needed to recover the 36 rank-one orders
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: numerical archive with synthetic multiplicative response and routing
"""
from collections import Counter
from io import BytesIO
from math import sin,cos,radians,sqrt
from pathlib import Path
import sys
import json

from PIL import Image,ImageDraw
from design282 import check
from design292 import SLOTS
from plot284 import font


def draw():
    primary = json.loads(Path("orders292.json").read_bytes())["runs"][0]
    audit = json.loads(Path("audit292.json").read_bytes())
    hist = Counter(v[0] for v in audit["orders"] if len(v)==1)
    bg,ink,gray,teal,blue,pale,orange = "#faf9f3","#132e44","#496172","#00695f","#305b83","#dce8e6","#b74b25"
    image = Image.new("RGB",(2400,1810),bg)
    d = ImageDraw.Draw(image)
    def txt(x,y,s,n=16,b=False,color=ink,anchor="lm"):
        d.text((2*x,2*y),s,font=font(n,b),fill=color,anchor=anchor)
    txt(42,36,"PRIMON     /     STUDY 292                                76 LEVELS     /     2,850 PAIRS",15,True,teal)
    txt(42,92,"Two calibration ratios restore the order map",36,True)
    txt(42,145,"Each sector is one possible ordering. Numbers count pairs certified by the spatial intervals and rank one.",18,False,gray)
    seen = set()
    for ix,(sign,extra) in enumerate([((1,1,1),[0,60,120]),((1,1,-1),[0]),((1,-1,1),[60]),((1,-1,-1),[120])]):
        cx,cy = 168+288*ix,343
        label = "   ".join("+" if sign[i]==sign[j] else "\u2212" for i,j in SLOTS[3:])
        txt(cx,197,label,20,True,ink,"mm")
        lines = sorted(a+b for a in [30,90,150]+extra for b in (0,180))
        for k,start in enumerate(lines):
            end = (lines+[lines[0]+360])[k+1]
            angle = radians((start+end)/2)
            u,v = cos(angle),sin(angle)
            w = [sqrt(3)*u+v,-sqrt(3)*u+v,-2*v]
            seq = sorted(range(6),key=lambda i:(
                sign[SLOTS[i][0]]*sign[SLOTS[i][1]],
                sign[SLOTS[i][0]]*sign[SLOTS[i][1]]*sum(w[j] for j in SLOTS[i])))
            key = ''.join(map(str,seq))
            check(key in hist and key not in seen,"angular order")
            seen.add(key)
            d.pieslice((2*cx-236,2*cy-236,2*cx+236,2*cy+236),-end,-start,
                       fill=teal if k%2 else blue,outline=bg,width=4)
            txt(cx+84*u,cy-84*v,str(hist[key]),15,True,"white","mm")
        txt(cx,490,str(len(lines))+" regions",18,True,ink,"mm")
    check(len(seen)==36,"coverage")
    txt(45,537,"Axes show relative log magnitudes. Cross signs above each disk follow 5\u00d713, 5\u00d717, 13\u00d717.",16,False,gray)
    d.line((86,1145,2314,1145),fill="#bccbce",width=3)
    txt(43,616,"How many individual orderings are certain?",25,True)
    for k,(name,title) in enumerate([("ideal","Ideal gas"),("exact_box","Spatial intervals alone"),
                                     ("exact_rank","Spatial with rank one"),("bounded_rank","With 0.1% pilot uncertainty")]):
        n = primary["summary"][name]["correct"]
        y = 666+k*48
        txt(45,y,title,17,True)
        d.rectangle((660,2*y-18,1930,2*y+18),fill=pale)
        d.rectangle((660,2*y-18,660+int(1270*n/2850),2*y+18),fill=teal if k!=1 else blue)
        txt(1152,y,f"{n:,} / 2,850",19,True,ink,"rm")
    txt(45,868,"Exact pilot    /    645 pairs admit two orders. Nine admit all 36. No incorrect certified orders.",18,True,orange)
    b = BytesIO()
    image.save(b,format="PNG")
    return b.getvalue()


if __name__=="__main__":
    data = draw()
    path = Path("MAP292.png")
    if sys.argv[1:]==["--write"]:
        with path.open("xb") as f:
            f.write(data)
    check(path.read_bytes()==data,"chart")
