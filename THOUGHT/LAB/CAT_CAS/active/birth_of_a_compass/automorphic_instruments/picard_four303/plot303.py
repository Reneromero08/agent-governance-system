"""Compare fourth moments inferred from independent spatial projections.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify303.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discriminate shared branch laws using a fourth arithmetic moment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: held-out 32045 shell at the 18 Study 302 locations
OFF-FRAME: conditional comparison of two specified numerical moment models
"""
import json,sys
from pathlib import Path
from io import BytesIO
from PIL import Image,ImageDraw,ImageFont

from math import log10
data=json.loads(Path("result303.json").read_bytes())
rows=data["cases"]
s=data["summary"]
calls=[v for row in rows for v in row["channels"]]
main=next(v for v in calls if v["packet"]==20)
paper,ink,muted,rule="#FAF9F5","#122C40","#4A6073","#D5DFE3"
teal,blue,red="#007569","#3C569D","#A83E25"
im=Image.new("RGB",(2920,2060),paper)
g=ImageDraw.Draw(im)


def text(x,y,t,n=16,c=ink,b=False,a="lm"):
    path="/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf"
    g.text((2*x,2*y),t,fill=c,font=ImageFont.truetype(path,2*n),anchor=a)


def line(x,y,u,v,c=rule,w=1):
    g.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)


text(46,44,"COMPASS    /    STUDY 303      +      GAUSSIAN NORM 32,045",16,teal,True)
text(46,104,"The fourth moment separates the two forecasts",43,ink,True)
text(46,159,"At lower orders the two mixtures agree. Their four-prime coefficients give different predictions at every measured level.",20,muted)
line(46,195,1410,195)
text(46,244,"Primary measurement",24,ink,True)
text(46,284,"Packet 20   /   r \u2248 66.60668   /   angular index 4",17,muted)
text(46,331,"Coefficient of the 5 \u00d7 13 \u00d7 17 \u00d7 29 term",18,ink,True)
for j,(name,v,c) in enumerate(zip(["Two branches","Grid A","Grid B","Three branches"],
                                    [main["two"],*main["observed"],main["three"]],
                                    [teal,ink,ink,red],strict=True)):
    y=385+j*61
    text(46,y,name,17,c,True)
    line(245,y,478,y,rule)
    line(478+v*29,y,478,y,c,10)
    text(640,y,f"{v:.8f}",17,c,True,"rm")
line(46,615,640,615)
text(46,660,"All 36 angular readings",22,ink,True)
for i,(x,n,title,c) in enumerate([(46,s["packets"][0],"Two-branch fits",teal),(346,s["packets"][1],"Three-branch fits",red)]):
    text(x,726,f"{n} / 36",37,c,True)
    text(x,774,title,18,ink)
text(46,841,"A fit must pass on both grids within 0.0001.",17,muted)
line(686,220,686,881)
text(730,244,"How precisely does each level measure k?",22,ink,True)
text(730,284,"Overlap of both angular channels and both grids",17,muted)
text(730,330,"Center r",16,muted,True)
text(1140,330,"Allowed fourth moment k",16,muted,True,"mm")
def axis(v):
    d=(v-1)*1e6
    return 1140+(1 if d>=0 else -1)*68*log10(1+abs(d)/10)
for d in [-1000,-100,0,100,1000]:
    x=axis(1+d*1e-6)
    line(x,352,x,834,teal if d==0 else rule)
    text(x,859,f"{1+d*1e-6:.4f}",14,muted,False,"mm")
for j,r in enumerate(rows):
    mainrow=any(c["packet"]==20 for c in r["channels"])
    y=366+j*26.5
    text(730,y,f"{r['r']:.7f}",15,ink,mainrow)
    x,b=map(axis,r["common"])
    color=blue if mainrow else teal
    line(x,y,b,y,color,4)
    for u in [x,b]:
        line(u,y-5,u,y+5,color,2)
    if mainrow:
        text(1376,y,"20",15,blue,True,"mm")
line(46,896,1410,896)
text(46,935,"Right panel uses a symmetric log scale around k = 1. The specified three-branch law has k = 2, far beyond the plotted range.",17,ink)
text(46,979,"Intervals use a numerical stress budget. Both channels share spatial coefficients. Other mixtures can approximate k = 1.",17,muted)
buf=BytesIO()
im.resize((1460,1030),Image.Resampling.LANCZOS).save(buf,format="PNG")
out=Path("FOUR303.png")
if sys.argv[1:]==["--write"]:
    with out.open("xb") as f:
        f.write(buf.getvalue())
if sys.argv[1:] not in (["--write"],["--check"]) or out.read_bytes()!=buf.getvalue():
    raise ValueError("plot replay")
