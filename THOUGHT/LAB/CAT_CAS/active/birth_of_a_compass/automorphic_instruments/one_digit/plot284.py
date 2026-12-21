"""Draw the frozen address diagram and the reversal obstruction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot284.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover coefficient addresses using Hecke identities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: anonymous signed monitor channels on the fixed archive
"""
from functools import cache
from io import BytesIO
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json
import sys

from design282 import Q,check


@cache
def font(n,strong):
    face = "DejaVuSans"+("-Bold" if strong else "")
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/"+face+".ttf",2*n)


def draw():
    design = json.loads(Path("frozen284.json").read_bytes())
    scores = json.loads(Path("score284.json").read_bytes())
    audit = json.loads(Path("audit284.json").read_bytes())
    check(scores["deployment"]["counts"]["injection"]==5700,"score")
    bg,ink,gray,teal,rust,pale = "#faf9f4","#142e40","#496171","#00756b","#b24527","#dce8e4"
    img = Image.new("RGB",(2560,1680),bg)
    d = ImageDraw.Draw(img)
    def txt(x,y,s,n=16,b=False,c=ink,anchor="lm"):
        d.text((2*x,2*y),s,font=font(n,b),fill=c,anchor=anchor)
    def box(x,y,w,h,c):
        d.rectangle((2*x,2*y,2*(x+w)-1,2*(y+h)-1),fill=c)
    def node(x,y,i,color):
        box(x,y-24,162,48,color)
        txt(x+81,y,str(tuple(design["addresses"][i])),21,True,bg,"mm")
    txt(48,38,"COMPASS     /     STUDY 284                                          76 ARCHIVED PICARD LEVELS",16,True,teal)
    txt(46,92,"How two extra channels reveal the wiring",38,True)
    txt(48,144,"Five anonymous readings admit six assignments. Two additional products give each address a distinct role.",20,c=gray)
    for i,(a,b,c) in enumerate(design["products"]):
        y = 225+72*i
        node(48,y,a,ink)
        txt(242,y,"\u00d7",27,True,ink,"mm")
        node(274,y,b,ink)
        txt(468,y,"=",24,True,ink,"mm")
        node(500,y,c,teal)
    txt(48,362,"The two green outputs are used only during calibration.",18,True,teal)
    box(718,197,2,179,pale)
    txt(765,215,"The anchor",20,True)
    txt(765,250,"C(2, 0) = C(1, 1)\u00b2 \u2212 1",23,True,teal)
    txt(765,314,"The remaining wire",20,True)
    txt(765,349,"(11, 10) follows by elimination.",19,c=gray)
    box(48,410,1184,2,pale)
    txt(48,456,"Can the input and output of the second product trade places?",25,True)
    txt(48,499,"Levels 53 and 62 admit this swap in separate archive boxes. One physical reading must satisfy both directions.",18,c=gray)
    txt(48,548,"LEVEL",15,True,gray)
    txt(195,548,"MINIMUM REVERSAL ERROR   /   MAXIMUM ALLOWED",15,True,gray)
    txt(939,548,"RATIO",15,True,gray)
    for i,label in enumerate(("53","62")):
        y = 590+i*61
        r = audit["reversal"][label]
        ratio = float(Q(r["residual_min"])/Q(r["allowed_max"]))
        color = teal if r["excluded"] else rust
        txt(48,y,label,23,True)
        box(195,y-10,680,20,pale)
        box(195,y-10,ratio*190,20,color)
        box(383,y-17,4,34,ink)
        txt(939,y,f"{ratio:.2f}\u00d7",20,True,color)
        txt(1040,y,"Swap excluded" if r["excluded"] else "Swap possible",18,True,color)
    txt(385,689,"1\u00d7 limit",15,True,ink,"mm")
    box(0,725,1280,115,ink)
    txt(48,762,"Any two distinct pure calibration levels suffice under the measurement model.",23,True,bg)
    txt(48,804,"The fixed twelve-level replay tolerated a corrupted record and detected all 5,700 ordered injections at 1%.",18,False,pale)
    out = BytesIO()
    img.save(out,format="PNG")
    return out.getvalue()


if __name__=="__main__":
    body = draw()
    f = Path("BIND284.png")
    if sys.argv[1:]==["--write"]:
        with f.open("xb") as dest:
            dest.write(body)
    else:
        check(sys.argv[1:]==["--check"],"usage")
    check(body==f.read_bytes(),"chart replay")
