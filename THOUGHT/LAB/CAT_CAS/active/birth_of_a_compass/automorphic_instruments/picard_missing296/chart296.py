"""A paired view of the accuracy and the failed intervention.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh chart296.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover an omitted Gaussian prime from global automorphy
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 56.20 <= r < 58.20
OFF-FRAME: cross-parity numerical diagnostic under supplied Hecke symmetry
"""

from io import BytesIO
import json
import sys
from math import log10
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

score = json.loads(Path("score296.json").read_bytes())
s = score["scores"]
d = json.loads(Path("diagnosis296.json").read_bytes())
paper = "#F8F8F4"
ink,muted,grid = "#142B42","#536779","#D8DFE2"
teal,blue,red = "#007E76","#405AC5","#A5381B"
im = Image.new("RGB",(2720,1632),paper)
g = ImageDraw.Draw(im)


def label(x,y,t,n=16,c=ink,b=False,anchor="lm"):
    f = "/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf"
    g.text((2*x,2*y),t,fill=c,font=ImageFont.truetype(f,2*n),anchor=anchor)


def line(x,y,u,v,c=grid,w=1):
    g.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)


def dot(x,y,c,r=5):
    g.ellipse((2*(x-r),2*(y-r),2*(x+r),2*(y+r)),fill=c)


label(53,40,"COMPASS    /    STUDY 296      +      PICARD SPECTRUM     56.20 - 58.20",15,teal,True)
label(53,91,"Recovering a prime outside the fitted wave",37,ink,True)
label(53,135,"30 + 11i  |  Prime norm 1,021     /     Largest fitted odd norm 841     /     15 new numerical candidates",19,muted)
line(53,167,1307,167)
label(53,205,"Two predicted weights per level",21,ink,True)
label(53,240,"Branch sign is fixed relative to 2 + i.",16,muted)
label(732,205,"Worst absolute error by level",21,ink,True)
label(732,240,"Both weights and three even coefficients, all resolutions",16,muted)
for j,c in enumerate([teal,blue]):
    dot(68+149*j,283,c,6)
    label(83+149*j,283,["Plus branch","Minus branch"][j],15,c,True)
for j,c in enumerate([teal,blue]):
    dot(749+185*j,283,c,5)
    label(763+185*j,283,["Spatial action","Direct projection"][j],15,c,True)
for i in range(-2,3):
    y = 455-68*i
    line(102,y,649,y,muted if i==0 else grid)
    label(87,y,str(i),15,muted,False,"rm")
for j in range(5,14,2):
    y = 319+(j-5)*34
    line(799,y,1304,y,red if j==5 else grid)
    label(785,y,"1e-"+str(j),15,red if j==5 else muted,False,"rm")
for i,row in enumerate(s):
    x = 118+36.8*i
    a,b = [455-68*v for v in row["values"][:2]]
    line(x,a,x,b,"#AEBEC9",2)
    dot(x-2,a,teal,5)
    dot(x+2,b,blue,5)
    u = 815+33.8*i
    for shift,k,c in [(-4,"full",teal),(4,"direct",blue)]:
        dot(u+shift,319+(-log10(row[k])-5)*34,c,4)
    if i%2==0:
        for t in (u,x):
            label(t,612,str(i+1),14,muted,False,"mm")
for x in (376,1052):
    label(x,640,"Candidate in spectral order",15,muted,False,"mm")
g.rounded_rectangle((106,1356,2614,1556),radius=22,fill="#F7E8DD")
label(76,710,"Failed control",19,red,True)
label(260,710,"Deleting residue zero changed none of the "+str(len(d["identical"]))+" fitted responses.",19,ink,True)
label(76,748,"Its smallest Bessel argument was %.1f. The solver already set every term above 120 to zero."%d["minimum_argument"],17,ink)
buf = BytesIO()
im.save(buf,format="PNG")
path = Path("MISSING296.png")
if sys.argv[1:]==["--write"]:
    with path.open("xb") as out:
        out.write(buf.getvalue())
elif sys.argv[1:]!=["--check"]:
    raise ValueError("mode")
if path.read_bytes()!=buf.getvalue():
    raise ValueError("replay")
