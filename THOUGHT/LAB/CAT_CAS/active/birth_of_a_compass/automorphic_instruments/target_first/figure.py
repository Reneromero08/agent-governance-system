"""Opening heights and exact arithmetic ambiguity.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: challenge rival primitive bases before paying for another observation
OFF-FRAME: scalar reflection bound, three character options, level-one eigenform and arbitrary reflected copies
"""
from pathlib import Path
import json,math,sys
from io import BytesIO
from PIL import Image,ImageDraw,ImageFont


def draw():
    pairs=json.loads(Path("interpolation.json").read_text())["details"]
    if {p["n"] for p in pairs}!={7,8,9} or len(pairs)!=20:
        raise ValueError("unexpected interpolation")
    img=Image.new("RGB",(1460,884),"#f7fafb")
    g=ImageDraw.Draw(img)
    ink="#102b41"
    green="#006b5a"
    orange="#a54425"
    muted="#4a6172"
    rule="#cddde1"
    def label(x,y,s,n=22,col=ink,b=False,a="lm"):
        font="/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf"
        g.text((x,y),s,font=ImageFont.truetype(font,n),fill=col,anchor=a)
    label(52,42,"PRIMON     /     MEASURING AN ARITHMETIC DIFFERENCE",19,green,True)
    label(50,99,"Nine readings can leave two waves indistinguishable",43,ink,True)
    label(52,153,"At scale 144, two families agree on the sign at three primes. Every mask starts at the same height.",24,muted)
    g.line((52,193,1408,193),fill=rule,width=2)
    label(52,228,"Prime removed",19,muted,True)
    label(677,228,"Height t on the critical line",19,muted,True,"mm")
    label(1205,228,"Original",19,muted,True,"mm")
    label(1347,228,"Twist",19,muted,True,"mm")
    X=lambda t:round(271+101*t)
    for t in (0.4,1,2,3,4,5,6,7,8):
        x=X(t)
        g.line((x,264,x,501),fill=rule,width=2)
        label(x,534,str(t),19,muted,False,"mm")
    g.rounded_rectangle((X(.4)-22,260,X(.4)+22,503),radius=20,fill="#dceae8")
    for j,p in enumerate((17,13,5,7)):
        y=291+60*j
        col=orange if j==3 else green
        label(58,y,"Mask "+str(p) if j<3 else "New mask 7",23,col,True)
        if j<3:
            g.line((X(.4),y,X(.4+4*math.pi/math.log(p)),y),fill=col,width=3)
        for h in range(3 if j<3 else 1):
            x=X(.4+h*2*math.pi/math.log(p))
            g.ellipse((x-11,y-11,x+11,y+11),fill=col)
        for x,sign in [(1205,"+1"),(1347,"+1" if j<3 else "-1")]:
            label(x,y,sign,26,col,True,"mm")
    label(370,471,"Same height, different arithmetic sign",22,orange,True)
    g.line((52,574,1408,574),fill=rule,width=2)
    label(52,617,"What the extra reading exposed",31,ink,True)
    label(52,666,"20 twisted waves each had an untwisted rival that matched all prior readings exactly.",23)
    label(52,704,"The rivals can use large, unrestricted real coefficients. All 20 pairs split at mask 7.",23)
    for j,(title,key) in enumerate([("Full L-value gap","full_gap"),("Spatial wave gap","spatial_gap"),("Mask 7 reading gap","prime7_gap")]):
        x=52+463*j
        label(x,790,"> "+str(math.floor(1000*min(p[key] for p in pairs))/1000),35,green,True)
        label(x,839,title+" across all 20 pairs",19,muted)
    buf=BytesIO()
    img.save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    path=Path("SWITCH.png")
    if sys.argv[1:]==["--check"]:
        if path.read_bytes()!=draw():
            raise ValueError("figure drift")
    elif len(sys.argv)==1:
        with path.open("xb") as f:
            f.write(draw())
    else:
        raise ValueError("arguments")
