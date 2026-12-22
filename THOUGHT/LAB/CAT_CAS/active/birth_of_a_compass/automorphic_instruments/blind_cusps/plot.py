"""Plot all phase estimates and the distinct weight-24 witness.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind transfer to holomorphic cusp forms
OFF-FRAME: theory with supplied leading cusp model, normalization and two candidate transports
"""
from collections import Counter
from io import BytesIO
import json
from math import sqrt
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont

from source import need


def chart():
    rows = json.loads(Path("results.json").read_bytes())["rows"]
    obs = json.loads(Path("obstruction.json").read_bytes())
    s = 2
    img = Image.new("RGB",(1290*s,760*s),"#FAFAF7")
    pen = ImageDraw.Draw(img)
    ink,sub,green,blue,grid = "#132D40","#435F70","#00736F","#5D45AF","#CBD6DB"
    def label(x,y,t,size=16,color=ink,bold=False,anchor="lm"):
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+
                                  ("-Bold" if bold else "")+".ttf",size*s)
        pen.text((x*s,y*s),t,font=font,fill=color,anchor=anchor)
    def line(points,color=grid,width=1):
        pen.line([(round(x*s),round(y*s)) for x,y in points],fill=color,width=width*s)
    def dot(x,y,r,col):
        pen.ellipse(((x-r)*s,(y-r)*s,(x+r)*s,(y+r)*s),fill=col)
    label(56,38,"PRIMON   /   BLIND TRANSFER     +     LIMITS OF IDENTIFICATION",15,green,True)
    label(54,90,"Two waves can share a reflection law",43,ink,True)
    label(56,143,"Six brightness readings and one phase predicted the reflection of 42 waves. A separate pair exposed what those readings miss.",17,sub)
    line([(630,190),(630,675)])
    label(56,205,"Blind test    /    42 forms",23,ink,True)
    label(56,246,"Phase at i / 4096. Each number counts waves.",17,sub)
    x,y,r = 312,442,148
    pen.ellipse(((x-r)*s,(y-r)*s,(x+r)*s,(y+r)*s),outline=grid,width=2*s)
    line([(85,y),(545,y)])
    line([(x,y-175),(x,y+175)])
    for (a,b),n in sorted(Counter(tuple(row["phase"]) for row in rows).items()):
        u,v = a/1e14,-b/1e14
        if v<0:
            line([(x+r*u,y+r*v),(x+r*u,y-r*v)],"#A79ADB",2)
        col = blue if b else green
        dot(x+r*u,y+r*v,16,col)
        label(x+r*u,y+r*v,str(n),16,"white",True,"mm")
    label(73,y,"-1",16,sub,True,"rm")
    label(556,y,"+1",16,sub,True)
    label(56,646,"24 need conjugation. 18 allow either rule.",18,ink,True)
    label(56,680,"Vertical lines connect conjugate phases.",16,sub)
    label(677,205,"Counterexample    /    weight 24",23,ink,True)
    label(677,246,"Two forms agree on every rounded reading.",17,sub)
    label(677,318,"Same weight          Same scale          Same phase",18,green,True)
    label(677,370,"Their prime-2 coefficients have opposite signs.",17,sub)
    a,b,c = obs["quadratic"]
    x0 = 938
    line([(682,504),(1216,504)])
    line([(x0,431),(x0,539)],ink)
    label(x0,563,"0",15,sub,False,"mm")
    for j,col in [(-1,blue),(1,green)]:
        val = (-b+j*sqrt(b*b-4*a*c))/(2*a)
        x1 = x0+val/21
        line([(x0,504),(x1,504)],col,7)
        dot(x1,504,11,col)
        label(x1,461,f"{val:+,.1f}",21,col,True,"mm")
    label(677,646,"One extra sign separates this pair.",18,ink,True)
    label(677,680,"Read it in the spatial wave or the prime gas.",16,sub)
    buf = BytesIO()
    img.save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    data = chart()
    if sys.argv[1:]==["--check"]:
        need(data==Path("CUSPS.png").read_bytes(),"plot drift")
    else:
        need(len(sys.argv)==1,"usage [--check]")
        with Path("CUSPS.png").open("xb") as f:
            f.write(data)
