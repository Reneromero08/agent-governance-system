"""Study 305. Visualize the recovered characters and spatial separation.

FRAME: calibration
CARRIER: software_orbit
REPRO: python -B verify305.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer observable constraints from moments on phase orbits and Picard waves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration and held-out shells at the 18 Study 303 locations
OFF-FRAME: resolves candidate relations under a supplied observable grammar
"""
from PIL import Image,ImageDraw,ImageFont
from math import cos,sin,pi,log10
from pathlib import Path
import json,sys,io

img = Image.new("RGB",(1500,835),"white")
p = ImageDraw.Draw(img)
navy,red,teal,grey,line = "#101a30","#d62a34","#00756e","#465873","#d9e1eb"


def label(x,y,t,s=21,c=navy,b=False,anchor="lm"):
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"
                              +("-Bold" if b else "")+".ttf",s)
    p.text((x,y),t,fill=c,font=font,anchor=anchor)


def dot(x,y,r,c):
    p.ellipse((x-r,y-r,x+r,y+r),fill=c)


def load(n):
    return json.loads(Path(n+"305.json").read_bytes())


phase = load("phase")["cases"]
rows = load("score")["rows"]
label(55,49,"STUDY 305     /     COMPASS     +     PRIMON GAS",19,red,True)
label(55,107,"When does a hidden relationship become visible?",47,navy,True)
p.line((55,156,1445,156),navy,2)
p.line((706,192,706,667),line,2)
label(55,211,"A    The rotating tesseract",30,navy,True)
label(55,253,"Where the same phase combination lands over a cycle",21,grey)
label(750,211,"B    The fourth power of 13",30,navy,True)
label(750,253,"Distance between the two forecasts, log scale",21,grey)
for x,k,title in [(196,"tracked","One vertex"),(524,"anonymous","All vertices pooled")]:
    y,r = 419,105
    p.line((x-r-12,y,x+r+12,y),line,2)
    p.line((x,y-r-12,x,y+r+12),line,2)
    p.ellipse((x-r,y-r,x+r,y+r),outline="#97a8bd",width=3)
    for j in range(1 if k=="tracked" else 4):
        a = -pi/4+j*pi/2
        u,v = x+r*cos(a),y-r*sin(a)
        p.line((x,y,u,v),red,3)
        dot(u,v,11,red)
    label(x,563,title,22,navy,True,"mm")
    label(x,604,"First lock at order "+str(phase[k]["train"]["degree"]),21,teal,True,"mm")
label(55,658,"Four equally weighted phases cancel until raised to power 4.",19,grey)
left,right,top,bottom = 852,1430,310,581
def Y(x):
    return bottom-(log10(x)+6)*(bottom-top)/7
cut = Y(2e-5)
p.rectangle((left,cut,right,bottom),"#fff1f0")
for e in [-6,-4,-2,0,1]:
    y = Y(10**e)
    p.line((left,y,right,y),line,2)
    label(left-16,y,"10^"+str(e),17,grey,False,"rm")
p.line((left,cut,right,cut),red,2)
label(right,cut-17,"Required separation   0.00002",16,red,True,"rm")
for t in rows:
    i=t["index"]
    x = left+14+i*(right-left-28)/17
    y = Y(t["separation"][1])
    dot(x,y,8,teal if t["distinguishes"] else red)
    label(x,606,str(i),16,navy,False,"mm")
label(750,658,"17 of 18 levels separate. Level 8 still admits both models.",20,grey)
p.rectangle((0,703,1500,835),"#f0f4f9")
label(55,748,"The sampling check caught a false lock",24,navy,True)
label(55,792,"On a 23:19 rotation, the two grids reported different relations. Neither survived a change of grid.",21,grey)
buf = io.BytesIO()
img.save(buf,format="PNG")
dest = Path("PHASE305.png")
if sys.argv[1:]==["--write"]:
    with dest.open("xb") as f:
        f.write(buf.getvalue())
elif sys.argv[1:]!=["--check"] or dest.read_bytes()!=buf.getvalue():
    raise ValueError("plot replay")
