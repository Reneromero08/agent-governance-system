"""Plot all recovered prime occurrences and composite decoys.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: read simultaneous good-prime losses in a noisy critical-line phase
OFF-FRAME: known gamma family, bounded conductor and erasures, unit local roots with real sum and determinant
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *
from io import BytesIO
from PIL import Image,ImageDraw,ImageFont
from math import hypot

ink="#102C41"
slate="#456173"
teal="#086A6F"
purple="#6550B4"
orange="#B34E23"
bg="#F8F8F4"
white="#FFFFFF"
gray="#CBD6D9"
image=Image.new("RGB",(2600,1610),bg)
pen=ImageDraw.Draw(image)
def txt(x,y,t,size=16,col=ink,bold=False,anchor="lm"):
    f=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if bold else "")+".ttf",size*2)
    pen.text((x*2,y*2),t,fill=col,font=f,anchor=anchor)
def rect_(x,y,w,h,c):
    pen.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=c)
def axis(x,y,u,v,c=gray):
    pen.line((2*x,2*y,2*u,2*v),fill=c,width=2)
report=get("grade")
data=sorted(zip(get("harmonics"),get("sealed")),key=lambda x:(x[1]["n"],len(x[1]["items"]),x[1]["ask"]))
txt(44,41,"PRIMON    /    COMPLEX PHASE                                      FOUR SYSTEMS    +    TWENTY RECORDS",14,teal,True)
txt(43,96,"When a prime goes quiet, its second harmonic survives",36,ink,True)
txt(45,145,"The reader tested every integer from 2 to 31 except perfect powers. Each row shows one masked wave.",18,slate)
rect_(44,184,786,501,white)
rect_(847,184,410,501,white)
txt(65,214,"Which factors are missing?",21,ink,True)
txt(65,254,"N",14,slate,True)
for i,d in enumerate(data[0][0]["bases"]):
    txt(145+28*i,254,str(d["b"]),13,ink,True,"mm")
for j,(r,f) in enumerate(data):
    y=274+16*j+8*(j//5)
    if not j%5:
        txt(65,y+39,str(f["n"]),16,slate,True)
    for i,d in enumerate(r["bases"]):
        col=teal if d["first_only"] else orange if d["d"]!=[0] else "#E9EFF0"
        rect_(134+28*i,y,22,12,col)
for x,c,caption in [(66,teal,"First harmonic visible"),(310,orange,"Zero trace"),(494,"#E9EFF0","No deletion")]:
    rect_(x,649,17,15,c)
    txt(x+27,658,caption,14,slate)
txt(872,214,"52 missing factors",21,ink,True)
txt(872,271,"27",42,teal,True)
txt(961,260,"visible in the",16,slate)
txt(961,283,"first harmonic",16,slate)
txt(872,346,"25",42,orange,True)
txt(961,335,"recovered despite",16,slate)
txt(961,358,"a silent first harmonic",16,slate)
rect_(873,400,348*27/52,14,teal)
rect_(873+348*27/52,400,348*25/52,14,orange)
txt(872,464,"428 absent factors",21,ink,True)
txt(873,506,"No false positives, including on",16,slate)
txt(873,531,"260 composite decoy slots.",16,slate)
txt(873,589,"496 weak readings skipped",18,purple,True)
txt(873,623,"No phase was carried across a gap.",15,slate)
rect_(44,704,1213,58,ink)
txt(67,733,"20 / 20 challenges passed",19,white,True)
txt(450,733,"The fixed point also passed. The selected point gave a wider margin.",17,white)
txt(46,783,"Bounds assume a known gamma factor, conductor up to 1,024 and at most four deleted degree-two factors with bases up to 31.",14,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("SIEVE.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("SIEVE.png","wb") as f:
        f.write(out.getvalue())
