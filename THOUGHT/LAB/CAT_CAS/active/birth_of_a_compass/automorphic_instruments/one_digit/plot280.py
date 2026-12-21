"""Display the sign intervals on the anchor transform, ordered by mode norm.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot280.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover the odd line from the even Fourier data and test exact rank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: resolves coefficient ratios at fixed spectral windows
"""
from functools import cache
from io import BytesIO
from PIL import Image,ImageDraw,ImageFont

from verify280 import Q,A,key,load,norm,modes,sign,Path,check
import sys


@cache
def font(px,b):
    face = "DejaVuSans"+("-Bold" if b else "")
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/"+face+".ttf",2*px)


def render():
    navy,gray,green,red,pale = "#112c3c","#465e70","#007e79","#c75432","#d9dfe3"
    img = Image.new("RGB",(2640,1720),"#faf9f5")
    d = ImageDraw.Draw(img)
    def text(x,y,t,size=16,b=False,color=navy,anchor="lm"):
        d.text((2*x,2*y),t,font=font(size,b),fill=color,anchor=anchor)
    def rect(x,y,w,h,c):
        d.rectangle((2*x,2*y,2*(x+w)-1,2*(y+h)-1),fill=c)
    rows = load("score280")["rows"]
    columns = sorted(modes(125),key=norm)[1:]
    text(46,40,"COMPASS    /    STUDY 280                                    PICARD   +   GAUSSIAN PRIMES",15,True,green)
    text(44,93,"Reading the odd wave from its even partner",39,True)
    text(46,141,"Each cell is one Fourier coefficient divided by the (2, 1) reference. The color shows what its interval forces.",19,False,gray)
    x0,y0,dx,dy = 159,233,28,6
    for x,c,t in [(46,green,"Positive"),(211,red,"Negative"),(385,pale,"Undecided")]:
        rect(x,178,22,15,c)
        text(x+32,186,t,16,True)
    text(1278,186,"40 Fourier modes ordered by squared length  \u2192",16,True,gray,"rm")
    def top(i):
        return y0+i*dy+(14 if i>=12 else 0)
    for j,m in enumerate(columns):
        x=x0+j*dx
        if j%4==0 or j==39:
            text(x+13,218,str(norm(m)),13,True,gray,"mm")
        for i,r in enumerate(rows):
            val = r["scores"][key(A)]["normalized"][key(m)]
            c = sign(tuple(map(Q,val))) if val else 0
            rect(x,top(i),dx-1,dy-1,{1:green,-1:red,0:pale}[c])
    text(46,253,"IDs 0\u201311",17,True)
    text(46,279,"Enclosed",15,False,gray)
    text(46,348,"IDs 12\u201375",17,True)
    text(46,374,"Conditional",15,False,gray)
    for i in (19,29,39,49,59,69,75):
        text(140,top(i)+3,str(i),13,False,gray,"rm")
    rect(46,738,1232,1,"#bbc6ca")
    text(46,769,"The first 12 windows inherit odd-wave existence and simplicity from Studies 270\u2013271.",18,True)
    text(46,801,"The other 64 rows assume those hypotheses and the growth bound. Gray intervals contain zero or lack a usable reference.",16,False,gray)
    text(46,831,"Anchor 2+i    /    Radius 25    /    Same 76 levels    /    Equal squared lengths can label different Gaussian modes.",14,False,gray)
    buf = BytesIO()
    img.save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    content = render()
    dest = Path("ODD280.png")
    if sys.argv[1:]==["--write"]:
        with dest.open("xb") as f:
            f.write(content)
    else:
        check(sys.argv[1:]==["--check"],"usage")
    check(content==dest.read_bytes(),"plot")
