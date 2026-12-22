"""Plot exact budgets and the two alternative last questions.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate repeated prime action from the prime square coefficient on signed waves
OFF-FRAME: level one holomorphic ring, even bounded weight, exact scalar observations, supplied coprime factorization for interpretation
"""
from design import *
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
image=Image.new("RGB",(2820,1740),bg)
pen=ImageDraw.Draw(image)
def txt(x,y,t,size=16,col=ink,bold=False,anchor="lm"):
    f=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if bold else "")+".ttf",size*2)
    pen.text((x*2,y*2),t,fill=col,font=f,anchor=anchor)
def rect_(x,y,w,h,c):
    pen.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=c)
def axis(x,y,u,v,c=gray):
    pen.line((2*x,2*y,2*u,2*v),fill=c,width=2)


from math import exp,pi,sqrt
def dot(x,y,r,c):
    pen.ellipse((2*x-2*r,2*y-2*r,2*x+2*r,2*y+2*r),fill=c)

import math

c=load("chosen")
w=load("minimum")
scores=load("audit")["counts"]
need({r[1] for r in c["sample"]}=={19} and [r[1] for r in c["tie"]]==[43,43],"paths")
txt(48,42,"PRIMON     /     GLOBAL COMPATIBILITY                                         LEVEL ONE     /     EXACT FOURIER COEFFICIENTS",15,teal,True)
txt(45,102,"Seven primes narrow the field. The eighth depends on the wave.",34,ink,True)
txt(48,151,"One nonzero cusp form of unknown even weight from 12 to 94. Each reading returns one exact, unnormalized prime coefficient.",18,slate)
rect_(45,192,530,498,white)
rect_(594,192,770,498,white)
txt(70,232,"Minimum worst-case readings",21,ink,True)
for n,label,color,y in [(14,"All primes chosen in advance",purple,303),(8,"Last prime chosen after seven replies",teal,425)]:
    txt(71,y,label,18,ink)
    for i in range(n):
        rect_(72+i*29,y+24,24,38,color)
    txt(74+n*29,y+43,str(n),24,color,True)
axis(71,528,545,528)
txt(71,568,"The cost counts replies only.",18,ink,True)
txt(71,608,"Finding a separating prime can require",17,slate)
txt(71,637,"search and exact arithmetic on candidates.",17,slate)
txt(622,232,"Why a fixed eighth prime can fail",21,ink,True)
txt(623,273,"Weights 88 and 94 give the same first 13 replies.",18,slate)
for i,p in enumerate(w["observed"]):
    x=654+i*51
    color=teal if i==13 else slate
    txt(x,331,str(p),16,color,True,"mm")
    if i<13:
        dot(x,388,10,slate)
        if i<12:
            axis(x+10,388,x+41,388)
    else:
        for off,t in [(-21,"88"),(21,"94")]:
            axis(x-41,388,x-9,388+off,teal)
            dot(x,388+off,9,teal)
            txt(x,388+off,t,11,white,True,"mm")
axis(986,301,986,438,orange)
txt(802,457,"7 measured",16,ink,True,"mm")
txt(1140,457,"6 skipped",16,orange,True,"mm")
txt(1317,457,"split",16,teal,True,"mm")
axis(621,492,1337,492)
txt(622,537,"The Compass compares predictions before asking.",19,ink,True)
txt(622,584,"50 ordinary inputs",18,slate)
txt(922,584,"5 or 6 candidates",17,slate)
txt(1172,584,"Ask at 19",19,teal,True)
txt(622,634,"2 constructed inputs",18,slate)
txt(922,634,"5 candidates",17,slate)
txt(1172,634,"Ask at 43",19,teal,True)
rect_(45,713,1319,90,ink)
txt(70,758,str(scores["spaces"])+" spaces",20,white,True)
txt(287,758,str(scores["pairRanks"])+" exact pair checks",20,white,True)
txt(630,758,"At level 16, even all squarefree replies can miss a central zero.",18,white,True)
txt(46,839,"The two dots at 43 represent distinct values, with no amplitude scale. The eight-query theorem allows primes beyond the diagram.",16,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("PRIMES.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("PRIMES.png","xb") as f:
        f.write(out.getvalue())
