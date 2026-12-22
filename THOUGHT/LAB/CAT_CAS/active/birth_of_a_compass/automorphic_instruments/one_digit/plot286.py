"""Plot actual intervals for the real site, including the closest pair.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot286.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover shared Hecke data across gas, space and complex angles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: conditional arithmetic readout and finite angular transforms
"""
from io import BytesIO
from pathlib import Path
from itertools import combinations
import json
import sys
from PIL import Image, ImageDraw
from plot284 import font
from design282 import check


def draw():
    read = lambda f:json.loads(Path(f+".json").read_bytes())
    cert = read("balls286")
    counts = read("score286")["all"]
    S = cert["scale"]
    vals = sorted((r[0][0],r[0][2],i) for i,r in enumerate(cert["rows"]))
    check(not any(r[0][1] for r in cert["rows"]),"real site")
    gap,i,j = min((y-x-r-t,i,j) for (x,r,i),(y,t,j) in combinations(vals,2))
    check(gap==1262996634511 and (i,j)==(5,11),"closest pair")
    bg,ink,gray,teal,rust,pale = "#faf9f4","#142e40","#496171","#00756b","#b24527","#dce8e4"
    im = Image.new("RGB",(2560,1820),bg)
    d = ImageDraw.Draw(im)
    def txt(x,y,t,n=16,b=False,c=ink,a="lm"):
        d.text((2*x,2*y),t,font=font(n,b),fill=c,anchor=a)
    def box(x,y,w,h,c):
        d.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=c)
    def line(x,y,X,Y,c,w=2):
        d.line((2*x,2*y,2*X,2*Y),fill=c,width=2*w)
    txt(46,38,"COMPASS     /     STUDY 286                                  GAUSSIAN PRIMES     5   \u00b7   13   \u00b7   17",16,True,teal)
    txt(44,93,"One normalized reading separates twelve waves",39,True)
    txt(46,146,"Order 4 at s = 10. Each interval includes uncertainty from the even spatial inversion and the infinite odd-series tail.",18,c=gray)
    def axis(v):
        return 110+685*(v-.925)/.135
    for k in range(7):
        x = axis(.93+.02*k)
        line(x,197,x,538,pale,1)
        txt(x,563,f"{.93+.02*k:.2f}",15,False,gray,"mm")
    txt(48,188,"ID",14,True,gray)
    for idx,(x,r,n) in enumerate(vals):
        y = 213+28*idx
        c = rust if n in (i,j) else teal
        txt(64,y,str(n),15,True,c,"mm")
        l,h = axis((x-r)/S),axis((x+r)/S)
        line(91,y,793,y,pale,1)
        line(l,y,h,y,c,4)
        for t in (l,h):
            line(t,y-6,t,y+6,c,1)
    box(829,194,402,367,"#ecf2ef")
    txt(851,231,"Closest pair",21,True)
    txt(851,266,"Levels 5 and 11, enlarged",17,False,gray)
    def zoom(v):
        return 862+334*(v-1.006)/.0036
    for x,r,n in vals:
        if n not in (i,j):
            continue
        l,h = zoom((x-r)/S),zoom((x+r)/S)
        box(l,327,h-l,18,rust)
        txt((l+h)/2,310,str(n),16,True,rust,"mm")
        if n==i:
            left = h
        else:
            right = l
    line(left,367,right,367,ink)
    for x in (left,right):
        line(x,356,x,378,ink)
    txt(1030,415,f"{gap/S:.7f} clear gap",22,True,ink,"mm")
    txt(1030,471,"All eight tested sites separate",18,True,teal,"mm")
    txt(1030,501,"all 66 pairs in this set.",18,True,teal,"mm")
    box(46,594,1186,2,pale)
    txt(46,633,"Predicting six mixed spatial coefficients on each of 76 levels",23,True)
    for r,(label,key) in enumerate((("Gas magnitude","gas_mixed"),("Masked complex series","angular_mixed"),("Prime means alone","angular_sums"),("Reversed pairing","angular_reversed"))):
        v = counts[key]["within"]
        y = 686+38*r
        txt(46,y,label,17,True)
        box(327,y-8,730,16,pale)
        box(327,y-8,730*v/456,16,teal if r<2 else rust)
        txt(1225,y,f"{v} / 456",18,True,ink,"rm")
    txt(46,866,"Lower panel uses the 0.03 endpoint criterion on reused numerical levels. The last 64 have conditional wave status.",17,False,gray)
    out = BytesIO()
    im.save(out,format="PNG")
    return out.getvalue()


if __name__=="__main__":
    body = draw()
    p = Path("TRIAD286.png")
    if sys.argv[1:]==["--write"]:
        with p.open("xb") as f:
            f.write(body)
    check(p.read_bytes()==body,"chart")
