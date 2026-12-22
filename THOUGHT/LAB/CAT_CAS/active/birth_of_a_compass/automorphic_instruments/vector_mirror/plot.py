"""Recovered channel transformations, ambiguity and transfer checks.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior
"""
from core import *
from PIL import Image,ImageDraw,ImageFont
from io import BytesIO
bg="#F6F6F2"
ink="#142D43"
slate="#485E6C"
deep="#03686E"
rust="#B24724"
pale="#D7E5E3"
im=Image.new("RGB",(2820,1740),bg)
d=ImageDraw.Draw(im)
@lru_cache(None)
def font(n,b):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf",2*n)
def t(x,y,v,n=17,c=ink,b=False,a="lm"):
    d.text((x*2,y*2),str(v),font=font(n,b),fill=c,anchor=a)
def rect(x,y,w,h,c):
    d.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=c)
t(44,44,"PRIMON    /    VECTOR REFLECTION",16,deep,True)
t(1362,44,"TWO QUADRATIC LATTICES    /    38 CHANNELS",16,slate,True,"rm")
t(42,103,"Each reflected value needs the whole wave",46,ink,True)
t(44,158,"Each row shows how the Compass combined the input channels. Teal adds a contribution and orange subtracts it.",20,slate)
mir=load("mirrors")
stats=load("audit")
branches=load("branch")
econ=load("economy")
for z,m in enumerate(mir):
    x=43+z*675
    rect(x,203,650,465,"white")
    n=len(m["matrix"])
    t(x+22,242,str(n)+" mixed channels",25,ink,True)
    t(x+624,242,"N = "+str(m["N"])+"    k = "+str(m["k"]),18,deep,True,"rm")
    L=325/n
    for i,row in enumerate(m["matrix"]):
        for j,v in enumerate(row):
            w=float(R(v))*econ[z]["trace"]/2
            q=(0,99,108) if w>0 else (182,68,25)
            fill=tuple(round(248+abs(w)*(a-248)) for a in q)
            rect(x+22+j*L,292+i*L,L-1,L-1,fill)
    t(x+184,638,"Input channel",15,slate,False,"mm")
    t(x+371,307,"REFLECTION",14,deep,True)
    t(x+371,346,str(len(m["history"]))+" fitting pairs",24,ink,True)
    t(x+371,379,str(econ[z]["pairs"])+" with trace supplied",16,slate)
    rect(x+371,410,253,1,pale)
    t(x+371,442,"PHASE TRANSLATION",14,deep,True)
    t(x+371,483,"Period "+str(econ[z]["trace"]),24,ink,True)
    v=branches[z]
    t(x+371,519,"Two possible cross terms",16,slate)
    for j,w in enumerate(v["candidates"]):
        active=(v["first"]+v["second"]+w-v["third"])%econ[z]["trace"]==0
        rect(x+371+63*j,544,53,46,deep if active else bg)
        t(x+397+63*j,568,w,23,"white" if active else slate,True,"mm")
    t(x+371,622,"One sign selected the teal value.",15,slate)
rect(43,696,1325,126,ink)
for j,(f,name) in enumerate([("spatial","Spatial predictions"),("mellin","Complex L-values"),("translation","Unseen phase shifts"),("gas","Direct series checks")]):
    a=sum(e[f]["within"] for e in stats)
    b=sum(e[f]["n"] for e in stats)
    t(72+332*j,739,name,17,"#9CE2D9",True)
    t(72+332*j,784,str(a)+" / "+str(b),29,"white",True)
t(44,847,"Matrix colors use a separate scale per system. Fitting pairs exclude the scale search. The one-sign test followed the original three-phase test.",15,slate)
out=BytesIO()
im.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("MIRROR.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("MIRROR.png","xb") as f:
        f.write(out.getvalue())
