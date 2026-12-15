"""Read two signs from four disjoint intervals of a common log contrast.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify270.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a nonempty wave family and recover an invariant after erasure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four existing odd Picard seed windows, no spectral search
OFF-FRAME: mathematical calibration of partial measurements on a Dirichlet billiard
"""
from functools import cache
from io import BytesIO
from PIL import Image,ImageDraw,ImageFont
from grade254 import load
from peel227 import save,mode,need


def render():
    f=load("field270.json")
    d=load("read270.json")
    u=f["unit"]
    cut=d["threshold"]/u
    fee=2*d["per_log"]/u
    bars=sorted((a/u,b/u,j) for j,(a,b) in enumerate(t["log_difference"] for t in f["rows"]))
    need(len(bars)==4 and d["least_size"]>u*fee,"Unsafe bars")
    ink,slate="#142d42","#466175"
    green,teal,red="#007569","#479E9B","#B64615"
    paper,rule,quiet="#F6FAF9","#D7E3E3","#E7F3F0"
    im=Image.new("RGB",(3200,2060),paper)
    draw=ImageDraw.Draw(im)
    @cache
    def font(size,b):
        face="DejaVuSans"+("-Bold" if b else "")
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/"+face+".ttf",2*size)
    def label(xx,y,t,size=21,c=ink,b=False,a="la"):
        draw.text((2*xx,2*y),t,font=font(size,b),fill=c,anchor=a)
    def line(x,y,X,Y,c,w=1):
        draw.line((2*x,2*y,2*X,2*Y),fill=c,width=round(2*w))
    def box(x,y,X,Y,c,r=0):
        draw.rounded_rectangle((2*x,2*y,2*X,2*Y),radius=2*r,fill=c)
    def dot(x,y,r,c):
        draw.ellipse((2*(x-r),2*(y-r),2*(x+r),2*(y+r)),fill=c)
    label(56,31,"COMPASS     /     STUDY 270",20,green,True)
    label(1544,31,"PICARD BILLIARD     /     FOUR ARCHIVED WINDOWS",20,green,True,"ra")
    label(54,74,"Two bits recover two hidden signs",49,ink,True)
    label(56,145,"Take two log magnitudes of the same infinite wave. Subtract the second from the first to get D.",25,slate)
    for x,t,h in [(50,"01     DIRECTION","D > 0   means the norm-10 coefficient is negative."),
                  (812,"02     SIZE","|D| > %.5f   means the norm-13 coefficient is positive."%cut)]:
        box(x,212,x+740,327,quiet,18)
        label(x+26,232,t,18,green,True)
        label(x+26,270,h,23,ink,True)
    box(50,354,1550,834,"white",20)
    X=lambda z:225+(z+.30)*955/.60
    label(77,404,"Wave",20,slate,True,"lm")
    label(225,404,"Log difference  D",20,ink,True,"lm")
    line(493,404,541,404,green,11)
    label(551,404,"Full wave",19,ink,False,"lm")
    line(710,404,758,404,"#B8DAD3",11)
    label(768,404,"With noise",19,ink,False,"lm")
    line(944,392,944,416,red,3)
    label(959,404,"Decision",19,ink,False,"lm")
    for x,h in [(1267,"Norm 10"),(1379,"Norm 13"),(1487,"Bits")]:
        label(x,404,h,19,slate,True,"mm")
    for a,b,col in [(-.30,-cut,"#F0F7F5"),(-cut,0,"#F8F5F1"),(0,cut,"#F0F7F5"),(cut,.30,"#F8F5F1")]:
        box(X(a),447,X(b),751,col)
    for j,(a,b,i) in enumerate(bars):
        y=487+j*74
        label(79,y,"ID  %02d"%i,25,ink,True,"lm")
        line(X(-.30),y,X(.30),y,rule)
        line(X(a-fee),y,X(b+fee),y,"#B8DAD3",22)
        line(X(a),y,X(b),y,green,22)
        for xx,sign in zip((1267,1379),d["target"][i],strict=True):
            label(xx,y-1,"+" if sign>0 else "\u2212",33,ink,True,"mm")
        label(1487,y,format(d["code"][i],"02b"),25,green,True,"mm")
    for a in (-cut,0,cut):
        line(X(a),443,X(a),759,red,2)
        label(X(a),778,"%+.5f"%a if a else "0",20,red,True,"ma")
    for x in (-.30,.30):
        label(X(x),778,"%+.2f"%x,20,slate,False,"ma")
    label(58,865,"Either bit leaves two possible waves. Both bits select one of the four.",30,ink,True)
    label(58,921,"The pale bars allow \u00b10.012 per log reading. Even the closest bar clears its decision line by 0.00002.",23,slate)
    label(58,969,"Model calculation at s = 7 and 7 + 98.31i. The size cutoff was learned from these four intervals.",21,slate)
    out=BytesIO()
    im.resize((1600,1030),Image.Resampling.LANCZOS).save(out,format="PNG")
    return out.getvalue()


if __name__=="__main__":
    save("BITS270.png",render(),mode())
