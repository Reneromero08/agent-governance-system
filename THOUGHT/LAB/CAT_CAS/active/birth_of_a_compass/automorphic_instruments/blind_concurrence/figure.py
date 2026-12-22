"""Show the common arithmetic response and a missing degree of freedom.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer complex Euler factors before testing scalar reflection
OFF-FRAME: known primes, at most two exceptional masks, supplied degree cap and gamma family
"""
from io import BytesIO
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,sys,cmath,math


def draw():
    audit=json.loads(Path("audit.json").read_text())
    proof=json.loads(Path("obstruction.json").read_text())
    lower=proof["intervention_gap"][0]
    navy="#172c41"
    green="#006956"
    copper="#aa4922"
    gray="#40576c"
    rule="#c4d2d7"
    img=Image.new("RGB",(1430,930),"#fafbfc")
    g=ImageDraw.Draw(img)
    def label(x,y,s,n=22,col=navy,b=False,a="lm"):
        font="/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf"
        g.text((x,y),s,font=ImageFont.truetype(font,n),anchor=a,fill=col)
    label(54,44,"PRIMON     /     COMMON ORIGIN",19,green,True)
    label(52,108,"A correct prediction can still hide a second wave",46,navy,True)
    label(54,166,"The Compass predicted all %d reflected values. A separate pair of waves shows the limit of that test."%audit["counts"]["answer"],24,gray)
    g.line((54,210,1376,210),fill=rule,width=2)
    label(54,257,"Two waves built from the same level-11 form",28,navy,True)
    label(54,305,"Each dot is one identical complex reading.",21,gray)
    label(54,376,"Mask",19,gray,True)
    for j,h in enumerate(["0.40","1.40","2.60","1.91","1.91"]):
        x=196+112*j
        label(x,354,h,19,navy,True,"mm")
        label(x,387,["0.5","0.5","0.5","0.37","0.63"][j],18,gray,False,"mm")
        for i,p in enumerate([2,3,5,7,11,13,17]):
            y=441+43*i
            if not j:
                label(79,y,str(p),19,navy,True,"mm")
                g.line((155,y,687,y),fill=rule,width=1)
            g.ellipse((x-10,y-10,x+10,y+10),fill=green)
    label(54,749,"Columns give Im(s) above Re(s). Each row drops",20,gray)
    label(54,778,"all multiples of the indicated prime.",20,gray)
    g.line((730,305,730,785),fill=rule,width=2)
    label(771,311,"Where a new reading separates them",25,navy,True)
    label(771,352,"Absolute gap for mask 3 on the real axis",20,gray)
    # Direct sum for the level-11 form at real s >= 3, coefficient source in emitter.
    from emit import series
    F=series(11)
    nodes=[2*cmath.cosh((0.5-s)*math.log(2)) for s in (0.5+.4j,0.5+1.4j,0.5+2.6j,.37+1.91j,.63+1.91j)]
    def gap(s):
        z=2**(.5-s)
        f=sum(a*n**(-s-.5) for n,a in enumerate(F) if n%3)
        return abs(f*z**6*math.prod(z+1/z-u for u in nodes))
    X=lambda v:round(853+(v-3)*195)
    Y=lambda v:round(700-300*v/.1)
    for t in (0,.025,.05,.075,.1):
        g.line((853,Y(t),1340,Y(t)),fill=rule,width=1)
        label(833,Y(t),str(t),18,gray,False,"rm")
    for t in (3,3.5,4,4.5,5,5.5):
        label(X(t),729,str(t),18,gray,False,"mm")
    curve=[(X(3+i/100),Y(gap(3+i/100))) for i in range(251)]
    g.line(curve,fill=copper,width=5)
    x,y=curve[-1]
    g.ellipse((x-10,y-10,x+10,y+10),fill=copper)
    label(1340,773,"At s = 5.5 the gap exceeds %.5f"%(.00001*int(lower*1e5)),21,copper,True,"rm")
    g.line((54,815,1376,815),fill=rule,width=2)
    label(54,861,"Five sample points leave one free parameter in this family. The sixth point determines it.",23,navy,True)
    label(54,900,"The curve uses 1,300 Fourier coefficients. The endpoint has an independent interval bound.",18,gray)
    buf=BytesIO()
    img.save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    path=Path("PAIR.png")
    if sys.argv[1:]==["--check"]:
        if path.read_bytes()!=draw():
            raise ValueError("figure drift")
    elif not sys.argv[1:]:
        with path.open("xb") as f:
            f.write(draw())
    else:
        raise ValueError("args")
