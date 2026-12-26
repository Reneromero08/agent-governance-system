"""Paired view of the same thirteen modes before and after the third prime.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the multiplicative waves and predict prime actions from anonymous spatial correspondences
OFF-FRAME: full inverse-paired quadratic lattice bank, index-prime actions and an odd finite abelian model
"""
from base import *
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO
im=Image.new("RGB",(2820,1750),"#F7F7F3")
pen=ImageDraw.Draw(im)
ink="#122F45"
muted="#486174"
colors=["#116D71","#AE4420","#6345A6"]
line="#DFE8E9"
@lru_cache(None)
def font(n,b):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf",2*n)
def txt(x,y,s,n=16,c=ink,b=False,a="lm"):
    pen.text((x*2,y*2),str(s),font=font(n,b),fill=c,anchor=a)
def rect(x,y,w,h,c):
    pen.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=c)
def dot(x,y,w,c):
    pen.ellipse(((x-w)*2,(y-w)*2,(x+w)*2,(y+w)*2),fill=c)
colors.append("#1C65A4")
r,L=next((r,L) for r,L in zip(load("extension"),load("basis")) if r["d"]==12451)
test=next(t for t in load("product_checks") if t["d"]==12451)
groups={}
for i,row in enumerate(L["phase"]):
    v=[row[r["rootlinks"][P.index(p)]] for p in (5,7,11)]
    need(all(x%5==0 for x in v),"phase")
    a,b,c=[x//5 for x in v]
    groups.setdefault((a,b),[]).append((i,c))
need(len(groups)==9 and all(len(set(c for i,c in g))==len(g) for g in groups.values()),"split")
txt(44,42,"PRIMON    /    ARITHMETIC WAVES",16,colors[0],True)
txt(1364,42,"DISCRIMINANT   \u221212,451",16,muted,True,"rm")
txt(42,100,"Reaching every lattice can still leave waves tied",41,ink,True)
txt(44,151,"Primes 5 and 7 connect all 13 lattice addresses. Four pairs of waves still give identical readings until we ask prime 11.",19,muted)
for panel in (0,1):
    cx=365+674*panel
    rect(cx-322,190,644,490,"white")
    txt(cx,229,["5 and 7    /    9 signatures","5, 7 and 11    /    13 signatures"][panel],24,ink,True,"mm")
    txt(cx,268,["Each box is one answer to the first two probes.","Color gives the third reading for each wave."][panel],16,muted,False,"mm")
    for a in range(3):
        x=cx-138+165*a
        txt(x,611,a,18,muted,True,"mm")
        for b in range(3):
            y=544-98*b
            g=groups[a,b]
            if a==0:
                txt(cx-249,y,b,18,muted,True,"mm")
            rect(x-79,y-45,158,90,"#F0F5F6" if panel or len(g)==1 else "#FDEEE6")
            for j,(i,c) in enumerate(g):
                u=x+61*(j-(len(g)-1)/2)
                dot(u,y,24,colors[c] if panel else ink)
                txt(u,y-1,i,17,"white",True,"mm")
    txt(cx+25,650,"Phase at prime 5",17,muted,True,"mm")
    txt(cx-247,295,"Prime 7",14,muted,True,"mm")
txt(44,716,"Numbers identify the 13 waves. The folded phase k gives a prime weight of 2 cos(2\u03c0k / 5).",17,muted)
for k in range(3):
    x=1051+114*k
    dot(x,716,10,colors[k])
    txt(x+18,716,"k = "+str(k),16,ink,True)
rect(44,757,1321,76,ink)
txt(67,794,"Waves 1 and 3 agree at 5 and 7. At 11 their weights are 0.618\u2026 and 2.",21,"white",True)
txt(1337,794,str(test["equalities"])+" coprime checks",19,"#A6E9D7",True,"rm")
txt(44,855,"Those checks rule out all normalized mixtures in this complete 13-dimensional theta space. The largest index tested in this certificate is "+str(test["largest"])+".",15,muted)
out=BytesIO()
im.save(out,format="PNG")
if "--check" in sys.argv:
    need(out.getvalue()==Path("MODES.png").read_bytes(),"plot drift")
else:
    with open("MODES.png","xb") as f:
        f.write(out.getvalue())
