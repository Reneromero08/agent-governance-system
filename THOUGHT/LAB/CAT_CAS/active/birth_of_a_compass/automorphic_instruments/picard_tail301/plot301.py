"""Draw the sealed sign constraints and the tightest near-zero case.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify301.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 can any admissible infinite odd expansion reverse the retained arithmetic pairing?
BRANCH_STATUS: OPEN
OFF_MOONSHOT: frozen Study 300 locations and all 48 relative reversals
OFF-FRAME: conditional analytic exclusion for bounded automorphic waves
"""
import json,sys
from pathlib import Path
from io import BytesIO
from PIL import Image,ImageDraw,ImageFont

proof=json.loads(Path("proof301.json").read_bytes())
tests=json.loads(Path("verdict301.json").read_bytes())["tests"]
rows=proof["rows"]
paper,ink,muted,rule="#FAF9F5","#122C40","#4A6073","#D5DFE3"
teal,blue,red="#007569","#3C569D","#A83E25"
im=Image.new("RGB",(2920,2060),paper)
g=ImageDraw.Draw(im)


def text(x,y,t,n=16,c=ink,b=False,a="lm"):
    path="/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf"
    g.text((2*x,2*y),t,fill=c,font=ImageFont.truetype(path,2*n),anchor=a)


def line(x,y,u,v,c=rule,w=1):
    g.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)


text(46,44,"COMPASS    /    STUDY 301      +      PICARD SPECTRUM",16,teal,True)
text(46,101,"The infinite tail cannot reverse the prime pairing",44,ink,True)
text(46,155,"For every qualifying odd wave in these windows, two coefficient ratios fix all three relative signs.",22,muted)
line(46,190,1410,190)
text(46,229,"Signs at all four window widths",23,ink,True)
text(46,273,"Center r",16,muted,True)
for x,s in [(251,"2 + i"),(355,"3 + 2i"),(458,"4 + i"),(590,"Excluded")]:
    text(x,273,s,16,muted,True,"mm")
for i,r in enumerate(rows):
    y=314+i*37
    line(46,y-19,655,y-19)
    text(46,y,f"{float(r['center']):.8f}",17,ink,i==0)
    calls=[t["cases"][i] for t in tests]
    for x,j in [(251,0),(355,1),(458,2)]:
        signs=[1 if j==0 else c["predicted"][j-1] for c in calls]
        if len(set(signs))!=1 or not signs[0]:
            raise ValueError("inconsistent signs")
        positive=signs[0]>0
        text(x,y,"+" if positive else "\u2212",23,teal if positive else blue,True,"mm")
    n=min(sum(w["robust"] for w in c["witnesses"]) for c in calls)
    text(590,y,f"{n} / 3",17,ink,True,"mm")
line(691,215,691,889)
text(732,229,"The closest approach to a sign change",23,ink,True)
text(732,272,"A\u2083\u2082 / A\u2082\u2081 at r \u2248 64.455476",19,ink)
text(732,312,"Window",15,muted,True)
text(1404,312,"Upper bound",15,muted,True,"rm")
def axis(x):
    return 851+365*(1+x/.0043)
for tick in [-.004,-.003,-.002,-.001,0]:
    x=axis(tick)
    line(x,340,x,564,red if tick==0 else rule,2 if tick==0 else 1)
    text(x,592,f"{tick:.3f}" if tick else "0",15,red if tick==0 else muted,False,"mm")
for j,b in enumerate(rows[0]["bounds"]):
    y=366+57*j
    text(732,y,["\u00b110\u207b\u00b9\u2070","\u00b110\u207b\u2079","\u00b110\u207b\u2078","\u00b110\u207b\u2077"][j],18,ink)
    lo,hi=[v/proof["Q"] for v in b["ratios"][1]]
    line(851,y,1215,y,rule)
    line(axis(lo),y,axis(hi),y,teal,9)
    for x in [axis(lo),axis(hi)]:
        line(x,y-8,x,y+8,teal,2)
    text(1404,y,f"{-((-b['ratios'][1][1]*10**7)//proof['Q'])/10**7:.7f}",17,teal,True,"rm")
text(732,647,"Even the widest interval stays below zero.",20,ink,True)
text(732,683,"Reversing this prime alone would require a positive ratio.",18,muted)
line(732,725,1410,725)
for x,n,s in [(735,"48 / 48","flips excluded"),(981,"16 / 16","originals agree"),(1210,"0 / 16","shifted matches")]:
    text(x,786,n,33,teal,True)
    text(x,838,s,18,ink)
line(46,914,1410,914)
text(46,947,"The first sign is fixed by convention. Reversing all three signs together leaves the pairing unchanged.",17,ink)
text(46,985,"The windows surround numerical candidates from Study 300. These bounds do not establish that an eigenvalue lies inside.",17,muted)
buf=BytesIO()
im.resize((1460,1030),Image.Resampling.LANCZOS).save(buf,format="PNG")
out=Path("TAIL301.png")
if sys.argv[1:]==["--write"]:
    with out.open("xb") as f:
        f.write(buf.getvalue())
if sys.argv[1:] not in (["--write"],["--check"]) or out.read_bytes()!=buf.getvalue():
    raise ValueError("plot replay")
