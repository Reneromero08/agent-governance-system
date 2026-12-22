"""Plot the completed angular branches and certified event intervals.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plot.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired Hecke span over one certified Picard window
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window
"""
from io import BytesIO
import json
from math import comb
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageFont

from segment import read, need, SCALE


def chart():
    data = read()
    events = json.loads(Path("events.json").read_bytes())
    s = 2
    img = Image.new("RGB",(1320*s,890*s),"#FAFAF7")
    pen = ImageDraw.Draw(img)
    ink,sub,green,blue,gold,red = "#132D40","#435F70","#00736F","#5D45AF","#AE5000","#AF325D"
    def label(x,y,t,size=16,color=ink,bold=False,anchor="lm"):
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+
                                  ("-Bold" if bold else "")+".ttf",size*s)
        pen.text((x*s,y*s),t,font=font,fill=color,anchor=anchor)
    def line(points,color,width=1):
        pen.line([(round(x*s),round(y*s)) for x,y in points],fill=color,width=width*s,joint="curve")
    def dot(x,y,color,radius):
        pen.ellipse(((x-radius)*s,(y-radius)*s,(x+radius)*s,(y+radius)*s),
                    fill=color,outline="white",width=2*s)
    def X(t):
        return 252+t*83
    def Y(z):
        return 414-z/300
    def value(t,sign):
        i = min(11,int(t))
        r = data["rows"][i]
        u = t-i
        return sum(comb(24,k)*u**k*(1-u)**(24-k)*(sum(a)+sign*sum(b))/(2*SCALE)
                   for k,(a,b) in enumerate(zip(r["even"],r["odd"],strict=True)))
    label(54,40,"PRIMON   /   PICARD SPECTRUM     +     CRITICAL LINE     /     s = 1 + it",15,green,True)
    label(52,90,"Equal strength can hide opposite phase",43,ink,True)
    label(54,140,"Of 15 intensity ties, six are true agreements. At the other nine, the two gases have opposite signs after completion.",18,sub)
    label(54,204,"Completed value",18,ink,True)
    for j,col,n in [(0,green,"Order +4"),(1,blue,"Order \u22124")]:
        line([(54,248+j*36),(91,248+j*36)],col,4)
        label(104,248+j*36,n,16,col,True)
    for i in range(13):
        x = X(i)
        line([(x,184),(x,514)],"#E5E8E8")
        line([(x,582),(x,775)],"#E5E8E8")
        label(x,540,str(i),16,ink,True,"mm")
    label(1274,540,"t",17,ink,True)
    for v in (-20000,0,20000,40000,60000):
        y = Y(v)
        line([(X(0),y),(X(12),y)],sub if v==0 else "#CDD7D9",2 if v==0 else 1)
        label(236,y,f"{v//1000}k" if v else "0",14,sub,False,"rm")
    for sign,col in [(1,green),(-1,blue)]:
        line([(X(i/100),Y(value(i/100,sign))) for i in range(1201)],col,4)
    rows = {"odd":(607,gold,"Agree"),"even":(654,red,"Opposite"),
            "plus":(710,green,"Zero of +4"),"minus":(757,blue,"Zero of \u22124")}
    for k,(y,col,name) in rows.items():
        label(54,y,name,18,col,True)
        label(209,y,str(sum(e["kind"]==k for e in events["events"])),18,col,True,"mm")
        line([(X(0),y),(X(12),y)],"#C4D2D6",2)
    for e in events["events"]:
        t = (e["lo"]+e["hi"])/(2*events["divisor"])
        y,col,_ = rows[e["kind"]]
        dot(X(t),y,col,7)
        if e["kind"]=="odd":
            dot(X(t),Y((value(t,1)+value(t,-1))/2),col,6)
    line([(54,802),(1258,802)],"#C4D2D6")
    label(54,830,"Neither gas vanishes at an agreement. The two gases never vanish together on this segment.",18,ink,True)
    label(54,862,"Curves use midpoint polynomials. Dots mark interval midpoints. Both branches share the same nonzero completion factor.",16,sub)
    buf = BytesIO()
    img.save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    payload = chart()
    if sys.argv[1:]==["--check"]:
        need(payload==Path("PAIR.png").read_bytes(),"plot drift")
    else:
        need(len(sys.argv)==1,"usage [--check]")
        with Path("PAIR.png").open("xb") as f:
            f.write(payload)
