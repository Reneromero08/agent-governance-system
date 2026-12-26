"""Show the common-sign quotient and the first spatial distinction.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: discover global lattice ambiguity hidden by every local quadratic measurement
OFF-FRAME: binary integral positive forms, unlabelled congruence counts, one minimum and binary spatial cutoffs
"""
from base import *
from functools import lru_cache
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

teal,rust,purple,blue=colors
txt(44,41,"PRIMON    /    LOCAL AND GLOBAL COMPATIBILITY",16,teal,True)
txt(1364,41,"DISCRIMINANT  -220559",16,muted,True,"rm")
txt(42,94,"Eight waves agree at every modulus",44,ink,True)
txt(44,147,"Four prime factors of 210 give 16 choices of signs. Reversing all four signs together describes the same lattice.",20,muted)
grid=next(g for g in load("heat")["groups"] if g["d"]==220559)
heat,labels,bits=load("heat")["heat"],load("secret"),load("bits")
co=load("sealed")
rect(44,182,1320,483,"white")
for x,title in [(85,"b"),(252,"Relative signs"),(455,"Second norm"),(634,"Bits"),(1004,"Normalized heat at t = 1")]:
    txt(x,213,title,17,ink,True,"mm")
for k,p in enumerate([2,3,5,7]):
    txt(172+54*k,248,str(p),15,muted,True,"mm")
def X(v):
    return 770+(v-1.179)*62000
for h in [1.18,1.182,1.184,1.186,1.188]:
    txt(X(h),248,format(h,".3f"),14,muted,False,"mm")
for j,i in enumerate(grid["ids"]):
    a,b,c=labels[i]
    v=float(R(heat[i]))
    y=289+j*48
    marked=not any(co[i]["prime"])
    col=rust if marked else teal
    if marked or j%2:
        rect(60,y-22,1286,44,"#FEF0E4" if marked else "#F4F8F7")
    txt(85,y,b,18,col,True,"mm")
    adjusted=b if b%4==1 else -b
    for k,p in enumerate([4,3,5,7]):
        need((adjusted-19)*(adjusted+19)%p==0,"root")
        plus=(adjusted+19)%p==0
        dot(172+54*k,y,13,teal if plus else purple)
        txt(172+54*k,y-1,"+" if plus else "\u2212",18,"white",True,"mm")
    txt(455,y,c,19,col,True,"mm")
    txt(634,y,"  ".join(map(str,bits[i])),17,ink,True,"mm")
    for h in [1.18,1.182,1.184,1.186,1.188]:
        rect(X(h),y-20,1,40,line)
    rect(770,y-1,X(v)-770,3,col)
    dot(X(v),y,8,col)
    txt(X(v)+15,y,format(v,".5f"),14,ink,True)
txt(44,694,"The two orange rows have no prime shells through 4,096. A spatial cutoff at 280 separates them.",19,rust,True)
rect(44,730,1320,91,ink)
for x,num,s in [(64,"14","Discriminants recovered"),(483,"52 / 52","Lattices identified"),(893,"98 / 98","Rival pairs separated by heat")]:
    txt(x,758,num,25,"#AEE7E3",True)
    txt(x,798,s,18,"white")
txt(44,849,"Signs are relative to the first row, with the sign at 2 fixed. Bits record answers to adaptive cutoff questions, in time order.",15,muted)
out=BytesIO()
im.save(out,format="PNG")
if "--check" in sys.argv:
    need(out.getvalue()==Path("SIGNS.png").read_bytes(),"plot drift")
else:
    with open("SIGNS.png","xb") as f:
        f.write(out.getvalue())
