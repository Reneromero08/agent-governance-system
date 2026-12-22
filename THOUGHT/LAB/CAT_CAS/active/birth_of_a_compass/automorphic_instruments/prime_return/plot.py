"""The four directions of the observed affine plane, then a precision counterexample.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an arithmetic field and recover the prime actions missing from one nonprincipal theta wave
OFF-FRAME: quadratic ideals, Fourier-shell access, a fixed real angular normalization and an odd order at two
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
txt(44,42,"PRIMON    /    THE GEOMETRY OF PRIME MEASUREMENTS",16,colors[0],True)
txt(1364,42,"DISCRIMINANT  \u22124027",17,muted,True,"rm")
txt(42,100,"Nine waves, four ways a prime can see them",44,ink,True)
txt(44,154,"Within each panel, waves of the same color give identical readings at every power of the listed primes.",20,muted)
rows=[a for a in load("odd_grade")["partitions"] if len(a["lines"])==3]
for i,v in enumerate(rows):
    x=43+336*i
    rect(x,196,315,350,"white")
    txt(x+157,234,"Prime "+str(v["probes"][0]),23,ink,True,"mm")
    for j,ids in enumerate(v["lines"]):
        for k in ids:
            a=x+83+74*(k%3)
            b=301+71*(k//3)
            dot(a,b,28,colors[j])
            txt(a,b,str(k+1),23,"white",True,"mm")
    txt(x+157,511,"Also "+", ".join(map(str,v["probes"][1:])),17,muted,False,"mm")
txt(44,581,"Any two different panels identify the wave. Every pair of waves shares a color in exactly one panel.",20,ink,True)
txt(44,620,"The other ten primes through 97 give the same answer for all nine waves. Colors are local to each panel.",16,muted)
rect(43,658,1324,181,ink)
stress=max([v for v in load("addition") if v["stress"]],key=lambda v:R(v["stress"]["factor"]))
w=stress["stress"]
txt(72,696,"WHY PRECISION STILL MATTERS     /     DISCRIMINANT  \u2212"+str(stress["D"]),15,"#90DFD9",True)
txt(71,744,"Two large differences nearly cancel",24,"white",True)
txt(72,789,"The sum shrinks the clearer gap by "+format(float(R(w["factor"])),",.0f")+"\u00d7.",17,"#E0EFF7")
for j,dv in enumerate(w["deltas"]):
    y=705+45*j
    a=float(R(dv))
    txt(647,y,"Prime "+str(w["primes"][j]),16,"white",True)
    rect(992+min(0,a)*173,y-8,abs(a)*173,16,"#7BDED5" if a>0 else "#FF9974")
    txt(1338,y,format(a,"+.8f"),17,"white",True,"rm")
rect(991,682,2,86,"#F1F7F6")
txt(647,795,"Sum",16,"white",True)
txt(1338,795,format(float(R(w["combined"])),"+.8f"),17,"#AEE7E3",True,"rm")
out=BytesIO()
im.save(out,format="PNG")
if "--check" in sys.argv:
    need(out.getvalue()==Path("PLANE.png").read_bytes(),"plot drift")
else:
    with open("PLANE.png","xb") as f:
        f.write(out.getvalue())
