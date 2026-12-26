"""Four shifts, one isolated prime and two Picard observation centers.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the missing local response, completion and channel matching from complex gas measurements
OFF-FRAME: bounded gamma and reflection search, entire prime erasure, scalar global transport, calibrated complex values
"""
from cube_grid import *
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO
im=Image.new("RGB",(2960,1880),"#F7F7F3")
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

teal,red,violet=colors
def stroke(x,y,u,v,c,w=2):
    pen.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)
def circle(x,y,r,c):
    pen.ellipse((2*(x-r),2*(y-r),2*(x+r),2*(y+r)),outline=c,width=3)
txt(44,42,"PRIMON    /    COMPLEX MEASUREMENTS",16,teal,True)
txt(1434,42,"FOUR SHIFTS    \u2022    SIXTEEN SITES",16,muted,True,"rm")
txt(40,101,"How a tesseract isolates a missing prime",44,ink,True)
txt(44,155,"Each axis adds one period to the imaginary part of s. Each vertex is a ratio of two wave measurements.",21,muted)
rect(44,197,690,408,"white")
rect(756,197,680,408,"white")
txt(70,232,"Ask about 5 by moving along 2, 3 and 7",23,ink,True)
axes=[(182,0),(0,128),(228,-39),(91,-72)]
def point(m):
    return (140+sum(x for j,(x,y) in enumerate(axes) if m>>j&1),
            403+sum(y for j,(x,y) in enumerate(axes) if m>>j&1))
for foreground in [False,True]:
    for m in range(16):
        for j in range(4):
            if m>>j&1:
                continue
            a=m|1<<j
            if (not (a&4))==foreground:
                stroke(*point(m),*point(a),teal if foreground else "#C2D1D9",3 if foreground else 2)
for m in sorted(range(16),key=lambda m:0 if m&4 else 1):
    x,y=point(m)
    if m&4:
        dot(x,y,7,"#B0C4D0")
    else:
        dot(x,y,15,red if m.bit_count()%2 else teal)
        txt(x,y-1,"\u2212" if m.bit_count()%2 else "+",19,"white",True,"mm")
txt(235,376,"2",17,ink,True,"mm")
txt(108,468,"3",17,ink,True,"mm")
txt(160,348,"7",17,ink,True,"mm")
txt(542,286,"5",17,muted,True,"mm")
txt(72,573,"Multiply the four + readings. Divide by the four \u2212 readings.",18,muted)
txt(784,232,"Which masks can the ratios identify?",23,ink,True)
val=load("validation")
for i,(title,key) in enumerate([("Off line   /   magnitude","outer_modulus"),("Off line   /   complex","outer"),("Critical line   /   magnitude","center_modulus"),("Critical line   /   complex","center")]):
    y=292+57*i
    txt(784,y,title,18,muted)
    n=val[key]["decision"]
    for j in range(21):
        rect(1068+j*12,y-11,9,22,(red if n<21 else teal) if j<n else line)
    txt(1408,y,str(n)+" / 21",18,ink,True,"rm")
txt(784,528,"16 subsets of {2, 3, 5, 7} and 5 cases involving prime 13.",17,muted)
txt(784,568,"On the line, every reflected ratio has magnitude one.",17,ink,True)
rect(44,629,1392,253,ink)
txt(70,667,"PICARD PREDICTION    /    NORM 32,045",17,"#98E7D8",True)
txt(70,718,"Four possibilities per split prime",24,"white",True)
txt(70,758,"Delete neither, one, its conjugate, or both.",18,"#DCEAF1")
txt(70,801,"The four phase responses distinguish",18,"#DCEAF1")
txt(70,830,"all 256 combinations in the certified model.",18,"#DCEAF1")
rows=load("window")[1]["rows"]
for i,row in enumerate(rows):
    x=658+i*212
    y=748
    txt(x,662,"Norm "+str(row["q"]),17,"white",True,"mm")
    stroke(x-65,y,x+65,y,"#365669",1)
    stroke(x,y-65,x,y+65,"#365669",1)
    circle(x,y,57,"#83A7B8")
    for j,v in enumerate(row["values"]):
        z=restore(v)
        dot(x+57*float(z.real),y-57*float(z.imag),5,["#F7F7F3","#6EE4D6","#FE9360","#D9B5FF"][j])
for i,label in enumerate(["Neither","First","Conjugate","Both"]):
    dot(606+i*202,847,6,["#F7F7F3","#6EE4D6","#FE9360","#D9B5FF"][i])
    txt(622+i*202,847,label,16,"white")
txt(44,911,"Top panels use direct spatial integrals of an eta product. Circles show interval predictions at height offset 3/8 on one archived Picard wave.",16,muted)
out=BytesIO()
im.save(out,format="PNG")
if "--check" in sys.argv:
    need(out.getvalue()==Path("CUBE.png").read_bytes(),"plot drift")
else:
    with open("CUBE.png","xb") as f:
        f.write(out.getvalue())
