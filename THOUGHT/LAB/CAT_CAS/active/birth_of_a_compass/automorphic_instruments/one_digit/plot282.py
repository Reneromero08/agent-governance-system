"""Render the pilot geometry and verified scores for Study 282.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot282.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a causal intervention from anonymous calibration responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: synthetic signed coefficient access with two phase switches
"""
from functools import cache
from io import BytesIO
from PIL import Image,ImageDraw,ImageFont
import json
import sys
from design282 import Path,check


@cache
def font(n,strong):
    name = "DejaVuSans"+("-Bold" if strong else "")
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/"+name+".ttf",2*n)


def render():
    frozen = json.loads(Path("frozen282.json").read_bytes())
    table = frozen["pilot"]
    seq = frozen["local"]["sequence"]
    stats = json.loads(Path("score282.json").read_bytes())["summary"]
    s = stats["replay"]
    bg,ink,gray,teal,rust = "#fbfaf6","#122e40","#495f72","#00766e","#b84927"
    image = Image.new("RGB",(2620,1650),bg)
    d = ImageDraw.Draw(image)
    def txt(x,y,t,n=17,b=False,color=ink,anchor="lm"):
        d.text((2*x,2*y),t,font=font(n,b),fill=color,anchor=anchor)
    def box(x,y,w,h,c):
        d.rectangle((2*x,2*y,2*(x+w)-1,2*(y+h)-1),fill=c)
    txt(48,40,"COMPASS   /   STUDY 282                      SYNTHETIC PHASE INTERVENTION",16,True,teal)
    txt(46,95,"Where did the second wave enter?",42,True)
    txt(48,147,"A signal entering before both switches flips twice. A signal entering between them flips once.",22,color=gray)
    box(86,225,1110,3,ink)
    for x,w,label,c in ((48,208,"Source",ink),(310,157,"Switch 1",teal),(520,241,"Local addition",rust),
                        (818,157,"Switch 2",teal),(1032,221,"Readout",ink)):
        box(x,196,w,61,c)
        txt(x+w/2,226,label,19,True,bg,"mm")
    txt(48,306,"Six frames selected before opening the 76 records",23,True)
    for i,tag in enumerate(seq):
        x = 367+149*i
        txt(x+67,355,"Frame "+str(i+1),16,True,gray,"mm")
        for j,sign in enumerate(table[tag]):
            box(x,379+j*64,135,55,teal if sign==1 else rust)
            txt(x+67,405+j*64,"+" if sign==1 else "\u2212",33,True,bg,"mm")
    txt(48,405,"Upstream response",21,True)
    txt(48,469,"Local response",21,True)
    txt(48,537,"Signs show the imposed modulation before drift and errors. The reader tests combinations that cancel linear drift.",17,color=gray)
    box(48,571,1205,1,"#b9c6cc")
    for x,k,label,c in ((48,"genuine_correct","Genuine classified correctly",teal),
                         (467,"injected_correct","Fixed injection detected",teal),
                         (874,"adaptive_indistinguishable","Following injector mimics source",rust)):
        txt(x,627,f"{s[k]:,} / {s['orders']:,}",31,True,c)
        txt(x,674,label,18,True)
    box(48,714,1205,1,"#b9c6cc")
    txt(48,752,"Replay at 1% replacement, both orders of every pair. Each frame reads 46 signed coefficients.",18,True)
    txt(48,791,"One arbitrary time per coefficient plus one failed channel. Remaining absolute error at most 0.0001.",17,color=gray)
    buf = BytesIO()
    image.save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    data = render()
    dest = Path("PHASE282.png")
    if sys.argv[1:]==["--write"]:
        with dest.open("xb") as f:
            f.write(data)
    else:
        check(sys.argv[1:]==["--check"],"usage")
    check(data==dest.read_bytes(),"plot")
