"""Plot midpoint polynomials and whole-interval certificates.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plot.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one certified odd eigenline, spatial Mellin integral and critical axis
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window
"""
from io import BytesIO
import json
from math import comb
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageFont
from recount import recount


def chart():
    data = json.loads(Path("count.json").read_bytes())
    intervals = recount(data)[1:]
    s = 2
    img = Image.new("RGB",(1200*s,675*s),"#FAFAF7")
    g = ImageDraw.Draw(img)
    ink,muted,teal,amber = "#162E41","#435F70","#006C70","#904510"
    def label(x,y,t,size=16,color=ink,bold=False,anchor="lm"):
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+
                                  ("-Bold" if bold else "")+".ttf",size*s)
        g.text((x*s,y*s),t,font=font,fill=color,anchor=anchor)
    def line(points,c,w=1):
        g.line([(round(x*s),round(y*s)) for x,y in points],fill=c,width=w*s,joint="curve")
    def X(t):
        return 96+87*t
    def Y(z):
        return 437-z/55
    label(57,40,"PRIMON     /     PICARD SPECTRUM                                      FOURTH ANGULAR HARMONIC",15,teal,True)
    label(54,91,"Where the two angular gases agree",42,ink,True)
    label(57,138,"The odd difference has six simple zeros on s = 1 + it for 0 \u2264 t \u2264 12.",23,muted)
    label(96,188,"Completed odd signal   Im I(1 + it)",16,ink,True)
    label(1140,188,"Amber bands contain one crossing each",16,amber,True,"rm")
    for i,j in intervals:
        g.rectangle((s*X(i),s*208,s*X(j),s*553),fill="#FCE6C3")
        label(X(i+.5),224,f"{i}\u2013{j}",15,amber,True,"mm")
    for k in (-5000,0,5000,10000):
        line([(X(0),Y(k)),(X(12),Y(k))],muted if k==0 else "#D1DBDE")
        label(82,Y(k),f"{k:,}",14,muted,False,"rm")
    curve = []
    for row in data["rows"]:
        b = [(l+r)/(2*data["scale"]) for l,r in row["bernstein"]]
        for j in range(101):
            u = j/100
            z = sum(c*comb(24,k)*u**k*(1-u)**(24-k) for k,c in enumerate(b))
            curve.append((X(row["left"]+u),Y(z)))
    line(curve,teal,4)
    for i in range(13):
        x,y = curve[i*101 if i<12 else -1]
        g.ellipse(((x-5)*s,(y-5)*s,(x+5)*s,(y+5)*s),fill=ink,outline="white",width=2)
        label(x,572,str(i),16,muted,True,"mm")
    label(1163,571,"t",18,ink,True)
    label(109,471,"Forced zero",15,teal,True)
    label(57,618,"Dots mark the integer checks. The curve shows the midpoint reconstruction.",16,muted)
    label(57,645,"The proof covers every interval. Agreement does not imply either gas vanishes.",16,ink,True)
    stream = BytesIO()
    img.save(stream,format="PNG")
    return stream.getvalue()


if __name__=="__main__":
    payload = chart()
    if sys.argv[1:]==["--check"]:
        if payload!=Path("CROSSINGS.png").read_bytes():
            raise ValueError("plot drift")
    elif not sys.argv[1:]:
        with Path("CROSSINGS.png").open("xb") as stream:
            stream.write(payload)
    else:
        raise ValueError("usage [--check]")
