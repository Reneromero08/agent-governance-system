"""Summarize matched dimensions and directly scored gas controls.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the obstruction to reflection from odd theta observations and transfer to complex gas
OFF-FRAME: signed unit residues, reciprocal heights, discrete exponent family, later odd character probes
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
def point(x,y,r,c):
    pen.ellipse((2*x-r*2,2*y-r*2,2*x+r*2,2*y+r*2),fill=c)


from math import cos,sin,pi
def line(x,y,u,v,c,w=1):
    pen.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)
def circle(x,y,r,c,w=1):
    pen.ellipse((2*(x-r),2*(y-r),2*(x+r),2*(y+r)),outline=c,width=2*w)
from math import log10
from cmath import phase
rows=get("scores")
a=get("audit")
txt(48,40,"PRIMON      /      FROM SPATIAL WAVES TO COMPLEX L-VALUES                             ODD THETA SERIES",16,teal,True)
txt(46,95,"Same number of channels. Different information loss.",36,ink,True)
txt(48,148,"At modulus 25 the Compass requested two extra readings. At 33 it requested six. Both systems exposed ten channels.",18,slate)
rect_(43,187,625,511,white)
rect_(688,187,565,511,white)
txt(65,223,"Reflection across 16 arithmetic systems",20,ink,True)
point(76,258,5,teal)
txt(90,258,"Recoverable",15,ink)
point(246,258,5,orange)
txt(260,258,"Requested",15,ink)
txt(644,258,"Extra / total",14,slate,False,"rm")
for j,r in enumerate(sorted(rows,key=lambda z:(z["m"],z["d"]))):
    y=294+j*25
    q,m,d=r["q"],r["m"],r["d"]
    hot=q in (25,33)
    if hot:
        rect_(57,y-12,593,24,"#FEF2DB")
    txt(73,y,str(q),15,ink,hot)
    for i in range(m):
        rect_(127+i*28,y-7,24,14,teal if i<m-d else orange)
    txt(632,y,f"{d} / {m}",15,ink,hot,"rm")
txt(713,223,"What the extra readings bought",20,ink,True)
txt(713,261,"Withheld complex coordinates on composite moduli",15,slate)
c=[z for z in rows if z["d"]]
for i,(label,n,color) in enumerate([("Learned map + requested readings",0,teal),
                                   ("Map fitted without extra readings",1,orange),
                                   ("Shifted labels",3,slate)]):
    y=306+61*i
    hits=sum(z["gas"][n] for z in c)
    txt(713,y,label,16,ink)
    txt(1220,y,f"{hits} / 60",17,color,True,"rm")
    rect_(714,y+18,504,8,"#E7ECED")
    if hits:
        rect_(714,y+18,504*hits/60,8,color)
line(714,490,1218,490,gray)
txt(713,528,"Where reflection sends a character",20,ink,True)
for i,(n,t,c) in enumerate([(7,"return to themselves",teal),(96,"return to their complex conjugate",purple),(24,"need information outside the visible space",orange)]):
    y=570+i*43
    txt(717,y,str(n),22,c,True)
    txt(776,y,t,16,ink)
txt(48,734,"The Compass chose its requests from spatial data before receiving the modulus, character names or any gas values.",17,ink,True)
txt(48,773,"Linear reconstruction on the full span. Counts are per test point. The two gas arguments were 0.5 + 1.37i and 0.33 + 3i.",15,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("RETURN.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("RETURN.png","wb") as f:
        f.write(out.getvalue())
