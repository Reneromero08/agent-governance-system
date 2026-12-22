"""Display the perimeter codes and the line brackets separately.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error contour.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: argument principle on the certified angular pair
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window
"""
from io import BytesIO
from pathlib import Path
import json
import sys
from PIL import Image, ImageDraw, ImageFont

from degree import run,need


def chart():
    result = run()
    segment = json.loads(Path("../picard_pair/segment.json").read_bytes())
    arcs = json.loads(Path("contour.json").read_bytes())["arcs"]
    s = 2
    img = Image.new("RGB",(1260*s,778*s),"#FAFAF7")
    pen = ImageDraw.Draw(img)
    ink,sub,green,blue,grid = "#132D40","#435F70","#00736F","#5D45AF","#CBD6DB"
    def label(x,y,t,size=16,color=ink,bold=False,anchor="lm"):
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+
                                  ("-Bold" if bold else "")+".ttf",size*s)
        pen.text((x*s,y*s),t,font=font,fill=color,anchor=anchor)
    def line(points,color=grid,width=1):
        pen.line([(round(x*s),round(y*s)) for x,y in points],fill=color,width=width*s,joint="curve")
    label(56,38,"PRIMON   /   PICARD SPECTRUM      +      CLOSED CONTOUR",15,green,True)
    label(53,87,"All 17 zeros lie on the critical line",42,ink,True)
    label(56,138,"One Gaussian spectral window, r near 64.45548. Both angular functions checked over all real parts for 0 \u2264 Im s \u2264 12.",18,sub)
    label(56,192,"1    Count zeros inside the rectangle by following its boundary",21,ink,True)
    def Y(n):
        return 486-25*n
    for n in (0,3,6,9):
        line([(107,Y(n)),(1115,Y(n))])
        label(88,Y(n),str(n),16,sub,False,"rm")
    for x in (107,275,611,779,1115):
        line([(x,246),(x,494)])
    for x,t in zip((191,443,695,947),("Bottom","Right side","Top","Left side")):
        label(x,226,t,15,sub,True,"mm")
    for j,(key,color,title) in enumerate([("plus",green,"+4"),("minus",blue,"\u22124")]):
        row = result["counts"][key]
        w = list(map("ENWS".index,row["word"]))
        x,n = 107,0
        points = []
        for i,(a,_) in enumerate(arcs):
            b = arcs[(i+1)%len(arcs)][0]
            points.append((x,Y(n)))
            x += 28*(abs(b[0]-a[0])+abs(b[1]-a[1]))/4096
            points.append((x,Y(n)))
            n += ((w[(i+1)%len(w)]-w[i]+1)%4-1)/4
        need(n==row["winding"] and x==1115,"graph")
        points.append((x,Y(n)))
        line(points,color,6 if j==0 else 2)
        label(1130,Y(n),str(int(n))+" turns",16,color,True)
        y = 618+j*43
        label(54,y,title,18,color,True)
        line([(107,y),(1115,y)])
        for r in segment["roots"][key]:
            X = 107+84*(r["lo"]+r["hi"])/(2*segment["divisor"])
            pen.ellipse(((X-7)*s,(y-7)*s,(X+7)*s,(y+7)*s),fill=color)
        label(1130,y,str(row["line"])+" zeros",16,color,True)
    label(56,518,"Cumulative turns of the half-plane labels along 96 arcs, starting at s = \u22122 and moving counterclockwise.",16,sub)
    label(56,570,"2    Locate the zeros on the line s = 1 + it",21,ink,True)
    for k in range(0,13,2):
        label(107+84*k,692,str(k),15,sub,False,"mm")
    label(1130,692,"t",15,sub)
    label(55,738,"Dots show bracket midpoints. The line counts exhaust both contour totals. Heights beyond this range remain open.",17,ink)
    buf = BytesIO()
    img.save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    data = chart()
    if sys.argv[1:]==["--check"]:
        need(data==Path("CONTOUR.png").read_bytes(),"plot drift")
    else:
        need(len(sys.argv)==1,"usage [--check]")
        with Path("CONTOUR.png").open("xb") as f:
            f.write(data)
