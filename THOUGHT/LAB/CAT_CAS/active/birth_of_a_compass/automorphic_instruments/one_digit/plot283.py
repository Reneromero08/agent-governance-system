"""The observation point and the weakest pair in the five-channel design.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot283.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify access that separates synchronized injection from source
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: synthetic signed coefficient access with public phase commands and optional monitor paths
"""
from functools import cache
from io import BytesIO
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json
import sys

from design282 import check
from select283 import read,gaps,S


@cache
def font(n,strong):
    face = "DejaVuSans"+("-Bold" if strong else "")
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/"+face+".ttf",2*n)


def draw():
    choice = json.loads(Path("choice283.json").read_bytes())
    graph = json.loads(Path("audit283.json").read_bytes())["geometry"]
    i,j = choice["scores"]["chosen"]["bottleneck"]
    gap = gaps(read(),i,j)
    bg,ink,gray,teal,rust,pale = "#faf9f4","#122d40","#486177","#02776d","#b84b2a","#dfe7e9"
    img = Image.new("RGB",(2640,1700),bg)
    d = ImageDraw.Draw(img)
    def txt(x,y,s,n=16,b=False,c=ink,anchor="lm"):
        d.text((2*x,2*y),s,font=font(n,b),fill=c,anchor=anchor)
    def box(x,y,w,h,c):
        d.rectangle((2*x,2*y,2*(x+w)-1,2*(y+h)-1),fill=c)
    txt(48,38,"COMPASS   /   STUDY 283                              SYNCHRONIZED INJECTION",16,True,teal)
    txt(46,90,"A second view of the same five coefficients",39,True)
    txt(48,140,"The injector follows every public switch. Only the protected monitor sees the modulated source before the addition.",19,c=gray)
    box(65,241,1155,3,ink)
    for x,w,s,col in [(48,151,"Source",ink),(251,146,"Sign P",ink),(550,134,"Sign R",ink),
                      (727,173,"Injection",rust),(948,132,"Sign Q",ink),(1127,143,"Output",ink)]:
        box(x,214,w,57,col)
        txt(x+w/2,242,s,19,True,bg,"mm")
    box(465,241,4,91,teal)
    box(459,235,16,16,teal)
    box(313,322,310,54,teal)
    txt(468,349,"Protected monitor",20,True,bg,"mm")
    txt(654,337,"Six frames flip P. Both readers see the same signs.",18,True)
    txt(654,367,"A persistent difference reveals the local addition.",17,c=gray)
    box(48,406,1222,1,pale)
    txt(48,449,f"Weakest third separation   /   Levels {i} and {j} at 1% replacement",23,True)
    txt(48,491,"Minimum amplitude difference in millionths of the unit. At least three channels must exceed 600.",18,c=gray)
    for k,(addr,r) in enumerate(zip(choice["coordinates"],choice["subset"],strict=True)):
        x=48+248*k
        value=gap[r]*10000/S
        good=value>600
        col=teal if good else rust
        box(x,532,229,146,"#f0f2ef")
        box(x,532,229,6,col)
        txt(x+114,566,str(tuple(addr)),19,True,ink,"mm")
        txt(x+114,610,f"{value:,.1f}",27,True,col,"mm")
        txt(x+114,650,"Above 600" if good else "Below 600",16,False,col,"mm")
    txt(48,725,"One channel may fail throughout. Each other path can lose one frame and tolerate linear drift.",19,True)
    txt(48,766,f"Of 1,035 pairs of channels, only {graph['edges']} have disjoint blind sets. No three are mutually disjoint.",17,c=gray)
    txt(48,802,"Five is the minimum for this comparison on the archive. The monitor and the common channel labels must be trusted.",17,c=gray)
    out=BytesIO()
    img.save(out,format="PNG")
    return out.getvalue()


if __name__=="__main__":
    body=draw()
    f=Path("TAP283.png")
    if sys.argv[1:]==["--write"]:
        with f.open("xb") as dest:
            dest.write(body)
    else:
        check(sys.argv[1:]==["--check"],"usage")
    check(body==f.read_bytes(),"chart replay")
