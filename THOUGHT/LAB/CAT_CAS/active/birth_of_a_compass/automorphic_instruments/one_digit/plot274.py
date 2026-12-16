"""All finite equal sums in the two detector tests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify274.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish spatial drift from a detector fault with one arbitrary reading
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived odd Picard fits and prior windows only
OFF-FRAME: calibrated log channels and synthetic interventions on the same measurements
"""
from functools import cache
from io import BytesIO
from math import log10
from itertools import combinations
from flint import ctx
from PIL import Image, ImageDraw, ImageFont
from catalogue274 import vector, distance
from score274 import read_fields, combine, T
from grade254 import load
from peel227 import save, mode, need


def render():
    ctx.prec = 288
    w = read_fields()
    p = [vector(row) for row in w]
    data = load("catalogue274.json")["results"]["2"]
    ink, gray, jade, rust = "#102F43", "#465E70", "#006F65", "#B34316"
    line, paper, white = "#CDDEDE", "#F3F8F7", "#FFFFFF"
    im = Image.new("RGB", (3200, 2260), paper)
    d = ImageDraw.Draw(im)
    @cache
    def font(size, bold):
        name = "DejaVuSans" + ("-Bold" if bold else "") + ".ttf"
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/"+name, size*2)
    def label(x, y, txt, sz=21, color=ink, bold=False, anchor="la"):
        d.text((2*x, 2*y), txt, font=font(sz, bold), fill=color, anchor=anchor)
    def rect(x, y, xx, yy, c, r=0):
        d.rounded_rectangle((2*x, 2*y, 2*xx, 2*yy), 2*r, fill=c)
    def stroke(x, y, xx, yy, c, width=1):
        d.line((2*x, 2*y, 2*xx, 2*yy), fill=c, width=2*width)
    def dot(x, y, r, c):
        d.ellipse((2*x-2*r, 2*y-2*r, 2*x+2*r, 2*y+2*r), fill=c)

    blue = "#3B5198"
    label(50, 32, "COMPASS    /    STUDY 274", 19, jade, True)
    label(1550, 32, "76 LEVELS    /    2,850 EQUAL SUMS", 19, jade, True, "ra")
    label(48, 69, "Can a faulty detector imitate a second wave?", 47, ink, True)
    label(50, 143, "Each point is one pair of archived waves. Both tests allow a stable bias at each height and one arbitrary bad log.", 22, gray)
    rect(44,202,1028,1019,white,18)
    rect(1050,202,1556,1019,white,18)
    label(79,229,"Where the two tests can separate the sources",28,ink,True)
    label(79,282,"Distance to closest known single wave",21,gray)
    def xx(z):
        return 176+111*(log10(z)+6)
    def yy(z):
        return 895-78*(log10(z)+6)
    def gridlabel(k):
        return ("%.*f"%(-k,10**k)) if k<0 else str(10**k)
    for k in range(-6,2):
        stroke(xx(10**k),yy(1e-6),xx(10**k),yy(10),line)
        stroke(xx(1e-6),yy(10**k),xx(10),yy(10**k),line)
        label(158,yy(10**k),gridlabel(k),17,gray,False,"rm")
        label(xx(10**k),920,gridlabel(k),17,gray,False,"mm")
    stroke(xx(.096),yy(1e-6),xx(.096),yy(10),jade,2)
    stroke(xx(1e-6),yy(.048),xx(10),yy(.048),blue,2)
    label(183,yy(.048)-27,"0.048",18,blue,True)
    label(xx(.096)+9,851,"0.096",18,jade,True)
    count = [0,0,0]
    pts = {}
    for i,j in combinations(range(76),2):
        q = vector(combine(w[i],w[j]))
        drift = max(abs(q[a]-q[a+1]) for a in (0,2))/T
        closest = min(distance(q,v) for v in p)/T
        need(1e-6 < drift < 10 and 1e-6 < closest < 10, "plot bounds")
        kind = 0 if drift > .096 else 1 if closest > .048 else 2
        count[kind] += 1
        pts[i,j] = xx(drift),yy(closest),kind
    need(count==[1874,257,719] and sum(count[:2])==data["detected"],"attribution")
    for x,y,k in sorted(pts.values(),key=lambda t:t[2]):
        dot(x,y,2.7,(jade,blue,rust)[k])
    for pair,u,v in [((30,31),460,363),((0,51),327,844),((4,5),848,378)]:
        x,y,k = pts[pair]
        stroke(x,y,u,v+11,ink,1)
        dot(x,y,7,ink)
        dot(x,y,4,white)
        label(u,v,"%d + %d"%pair,20,ink,True,"mm")
    label(568,976,"Largest change between heights",22,gray,True,"mm")
    label(1082,235,"What separates them",27,ink,True)
    for i,(col,title,a,b) in enumerate([
        (jade,"Spatial drift","A single wave cannot explain","the change between heights."),
        (blue,"Catalogue only","The change is small, but no","known single fits both heights."),
        (rust,"Indistinguishable","A single wave with faulty gains","can produce the same record.")]):
        top = 314+220*i
        label(1082,top,"{:,}".format(count[i]),42,col,True)
        label(1082,top+60,title,24,col,True)
        label(1082,top+105,a,21,gray)
        label(1082,top+138,b,21,gray)
        if i<2:
            stroke(1082,top+194,1520,top+194,line)
    label(50,1043,"Natural log contrasts on logarithmic axes. Each test uses both amplifier settings and 80 signed spatial samples.",21,gray)
    label(50,1077,"Ordinary error up to 0.012 per log. At most 36 logs for drift or 40 with the catalogue. The numerical fits are reused.",21,gray)
    buf = BytesIO()
    im.resize((1600,1130),Image.Resampling.LANCZOS).save(buf,format="PNG")
    return buf.getvalue()


if __name__ == "__main__":
    save("FAULT274.png",render(),mode())
