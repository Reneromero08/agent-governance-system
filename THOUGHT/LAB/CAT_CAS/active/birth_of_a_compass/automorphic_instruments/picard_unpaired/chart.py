"""Plot what the opening excludes before the square is observed.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection partners and angular geometry without supplied pairings
OFF-FRAME: full Gaussian level, known norm dictionary, normalized Hecke laws, finite mixtures
"""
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

q=get("pencils")
keys=get("keys")
scores=get("scores")
ids=sorted(range(len(keys)),key=lambda i:(q[i]["k"],keys[i][2],len(q[i]["survivors"]),i))
txt(50,42,"PRIMON     /     PICARD SPECTRUM                                      THE GEOMETRY OF GLOBAL COMPATIBILITY",15,teal,True)
txt(48,101,"Which angular orders survive before the extra reading?",36,ink,True)
txt(50,151,"Each column is one mixture. Each row tests a possible order against the Hecke bound at 19 split primes.",20,slate)
for label,c,x in [("True order",teal,142),("Alternative still open",orange,361),("Excluded by the opening",gray,686)]:
    rect_(x,193,19,19,c)
    txt(x+30,202,label,17,ink)
txt(52,257,"Order",16,slate,True)
txt(142,257,"20 triples    /    conditional on three components",17,ink,True)
txt(785,257,"15 quartets    /    four certified under cap",17,ink,True)
for h,n in enumerate(angles):
    y=284+43*h
    txt(98,y+17,str(n),18,ink,True,"rm")
    for l,i in enumerate(ids):
        x=142+31*l+(23 if l>=20 else 0)
        need(n!=keys[i][2] or n in q[i]["survivors"],"false exclusion")
        rect_(x,y,26,34,teal if keys[i][2]==n else orange if n in q[i]["survivors"] else gray)
        if keys[i][2]==n:
            point(x+13,y+17,3,white)
for a,b,x in [(0,20,142),(20,35,785)]:
    count=sum(len(q[i]["survivors"])==1 for i in ids[a:b])
    txt(x,571,f"{count} of {b-a} have one surviving order",20,teal,True)
rect_(46,616,1201,115,ink)
for j,(name,t) in enumerate(zip(["Always ask for 25","Always ask for 169","Choose after opening"],
                               [*scores["control"]["fixed"],scores["total"]["correct"]])):
    txt(77+395*j,648,name,18,white)
    txt(77+395*j,695,f"{t}/35 correct",26,white,True)
txt(50,768,"The retrospective exclusion test uses only the opening. The three readers below the grid each used one extra prime square.",16,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("ORDER.png").read_bytes()==out.getvalue(),"chart drift")
else:
    with open("ORDER.png","xb") as f:
        f.write(out.getvalue())
