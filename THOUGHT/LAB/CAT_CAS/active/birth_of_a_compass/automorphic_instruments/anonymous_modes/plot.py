"""Show the first committed test in the elementary order-27 bank.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the group law from rankings and separate prediction across waves from prediction across primes
OFF-FRAME: linked anonymous rows, odd abelian family, generic real character readings, direct prime access
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../prime_return").resolve()))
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

teal,orange,purple=colors
meta=load("labelled")
k=next(i for i,v in enumerate(meta) if load("score")[v["bank"]]["name"]=="3x3x3")
m=meta[k]
j=m["labels"].index(149)
rows=load("complex")[k]
r=load("rivals")["banks"][m["bank"]]["masks"][3]
z=[C(*map(R,v["coeff"][j])) for v in rows]
actual=[float(x.real) for x in z]
rival=[float((x*C(0,2*R.pi()*t/3).exp()).real) for x,t in zip(z,r)]
levels=sorted(set(round(x,4) for x in actual))
need(len(levels)==3 and r[:3]==[0,0,0] and r[3]!=0,"example")
txt(48,42,"PRIMON    /    GEOMETRY OF GLOBAL COMPATIBILITY",16,teal,True)
txt(1360,42,"27 WAVES     /     PRIME 149",16,muted,True,"rm")
txt(46,103,"Four readings decide which twists fit the data",39,ink,True)
txt(48,160,"Both families agree at the other 45 primes on every wave. At 149, even the first three readings are identical.",21,muted)
rect(44,206,1320,282,"white")
txt(70,239,"Wave ID",17,muted,True)
for i in range(27):
    x=225+42*i
    txt(x,239,i,15,ink,i<4,"mm")
    for y,values in [(304,actual),(358,rival)]:
        rect(x-19,y-20,38,40,colors[levels.index(round(values[i],4))])
    if i<4:
        rect(x-18,266,36,5,ink if i<3 else orange)
txt(70,304,"Observed",18,ink,True)
txt(70,358,"Rival",18,ink,True)
for i,x in enumerate(levels):
    rect(72+i*157,424,23,23,colors[i])
    txt(106+i*157,435,format(x,"+.4f"),17,ink,True)
txt(583,435,"Wave 3",18,orange,True)
txt(673,435,"measures +0.0249. The rival predicts +1.0649.",18)
txt(48,539,"How many assignments remain?",25,ink,True)
txt(48,581,"Each independent reading fixes one choice out of three.",17,muted)
for i,count in enumerate([81,27,9,3,1]):
    x=49+119*i
    for j0 in range(count):
        dot(x+9*(j0%9)+4,626+9*(j0//9),3.4,teal)
    txt(x+38,737,count,24,ink,True,"mm")
    txt(x+38,769,("Start" if i==0 else "After "+str(i)),15,muted,False,"mm")
rect(665,523,2,254,line)
txt(709,539,"What the real readings still hide",25,ink,True)
txt(709,581,"Conjugating every coefficient preserves all real products.",17,muted)
txt(709,617,"One sign selects the complex L-value for wave 0.",17,muted)
for i,(f,caption) in enumerate([("value","Correct orientation"),("flip","Reversed orientation")]):
    y=669+59*i
    v=C(*map(R,rows[0][f]))
    txt(709,y,caption,18,[teal,orange][i],True)
    txt(1357,y,f"{float(v.real):.8f} {float(v.imag):+.8f} i",21,ink,True,"rm")
rect(0,809,1410,67,ink)
txt(48,842,"Weight 12     /     Affine character shifts over three elements     /     s = 5 + 1.25i     /     81 assignments within the stated family",17,"white")
out=BytesIO()
im.save(out,format="PNG")
if "--check" in sys.argv:
    need(out.getvalue()==Path("MODES.png").read_bytes(),"plot drift")
else:
    with open("MODES.png","wb") as f:
        f.write(out.getvalue())
