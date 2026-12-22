"""Show the actual branching cuts and the minimum number of questions.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-bit transfer on higher-dimensional Hecke spaces
OFF-FRAME: theory using supplied family, algebra and gas access
"""
import json
from io import BytesIO
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont


def chart():
    plans = json.loads(Path("trees.json").read_bytes())
    budgets = json.loads(Path("batch.json").read_bytes())
    proof = json.loads(Path("proof.json").read_bytes())
    p = plans["panels"][8]
    Q = plans["scale"]
    scale = 2
    img = Image.new("RGB",(1320*scale,800*scale),"#FAFAF7")
    pen = ImageDraw.Draw(img)
    ink,sub,green,blue,grid = "#122D40","#435F70","#00736F","#5D45AF","#CBD6DB"
    def text(x,y,t,size=16,color=ink,bold=False,anchor="lm"):
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+
                                  ("-Bold" if bold else "")+".ttf",size*scale)
        pen.text((x*scale,y*scale),t,font=font,fill=color,anchor=anchor)
    def line(points,color=grid,w=1):
        pen.line([(round(scale*x),round(scale*y)) for x,y in points],fill=color,width=w*scale)
    def xy(point):
        x,y = point
        return (386+2600*(x-1),490-2600*y)
    def cuts(poly,node,level):
        if not isinstance(node,list):
            return
        x,y,t,a,b = node
        def val(pt):
            return x*pt[0]+y*pt[1]-t/(2*Q)
        parts = [[],[]]
        ends = []
        for m,n in zip(poly,poly[1:]+poly[:1]):
            u,v = val(m),val(n)
            parts[int(u>0)].append(m)
            if (u>0)!=(v>0):
                cross = tuple(i+(j-i)*u/(u-v) for i,j in zip(m,n))
                ends.append(xy(cross))
                for side in parts:
                    side.append(cross)
        if len(ends)!=2:
            raise ValueError("cut geometry")
        cuts(parts[0],a,level+1)
        cuts(parts[1],b,level+1)
        line(ends,[ink,green,blue][level],4-level)
    text(54,37,"PRIMON   /   ACTIVE OBSERVATION      +      A SINGLE COMPLEX GAS VALUE",15,green,True)
    text(52,89,"Three questions with feedback, five without",42,ink,True)
    text(54,139,"At weight 84, seven waves share one reflection law. Each reply says which side of a line contains the gas value.",18,sub)
    text(54,198,"Weight 84, untwisted",21,ink,True)
    for j,title in enumerate(["First cut","Second","Third"]):
        x = 332+j*119
        line([(x,198),(x+25,198)],[ink,green,blue][j],4-j)
        text(x+32,198,title,15,sub)
    poly = [(.88,-.065),(1.12,-.065),(1.12,.1),(.88,.1)]
    for u in [.9,.95,1,1.05,1.1]:
        x = xy((u,0))[0]
        line([(x,230),(x,659)],"#E4E9E9")
        text(x,682,f"{u:.2f}",15,sub,False,"mm")
    for v in [-.05,0,.05,.1]:
        y = xy((0,v))[1]
        line([(74,y),(698,y)],"#E4E9E9")
        text(65,y,f"{v:.2f}",14,sub,False,"rm")
    cuts(poly,p["policy"],0)
    line([xy(q) for q in poly+[poly[0]]])
    for i,(a,b) in enumerate(p["centers"]):
        x,y = xy((a/Q,b/Q))
        code = proof[8]["codes"][i]
        r = 2600*(1/128+p["radius"]/Q)
        col = green if code[0]=="1" else blue
        pen.ellipse(((x-r)*scale,(y-r)*scale,(x+r)*scale,(y+r)*scale),fill=col)
        text(x,y,code,14,"white",True,"mm")
    text(388,715,"Real part horizontally, imaginary part vertically",15,sub,False,"mm")
    text(770,198,"Minimum binary replies",21,ink,True)
    text(770,239,"Batch counts at the adaptive precision limit",16,sub)
    for x,t in zip([812,940,1065,1199],["Weight","Adaptive","Batch","Twisted batch"]):
        text(x,292,t,15,ink,True,"mm")
    for i in range(6):
        y = 333+48*i
        line([(770,y-24),(1262,y-24)])
        j = 2*i
        n = (i+2).bit_length()
        for idx,(x,num) in enumerate(zip([812,940,1065,1199],
                            [36+12*i,n,budgets[j]["lower"],budgets[j+1]["lower"]])):
            color = green if idx==1 else blue if idx>1 and num>n else ink
            text(x,y,str(num),19,color,idx==1 or i==4,"mm")
    line([(770,597),(1262,597)])
    text(770,640,"Feedback saved replies on 8 of 12 panels.",18,green,True)
    text(770,679,"The twist removes prime 2. Precision varies by panel.",15,sub)
    line([(54,741),(1260,741)])
    text(54,771,"Disks include the 1/128 reading error and the Euler remainder. Labels show the actual reply sequences. Each new cut stays inside its parent region.",15,sub)
    buf = BytesIO()
    img.save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    data = chart()
    if sys.argv[1:]==["--check"]:
        if data!=Path("PROJECTION.png").read_bytes():
            raise ValueError("plot drift")
    elif len(sys.argv)==1:
        with Path("PROJECTION.png").open("xb") as out:
            out.write(data)
    else:
        raise ValueError("usage [--check]")
