"""Display finite prime and square enclosures and the branch decision.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test a one-class operator identity on genuine Picard waves
OFF-FRAME: supplied automorphy, spectral interval and projected spatial access
"""
from io import BytesIO
import json
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont


def render():
    data = json.loads(Path("return.json").read_bytes())
    proof = json.loads(Path("audit.json").read_bytes())
    S = data["scale"]
    scale = 2
    im = Image.new("RGB",(1320*scale,930*scale),"#FAFAF7")
    pen = ImageDraw.Draw(im)
    ink,sub,green,blue,red,grid = "#152F42","#415B70","#00736F","#5941AA","#B03D27","#CCD5DC"
    def label(x,y,s,size=16,c=ink,bold=False,anchor="lm"):
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+
                                  ("-Bold" if bold else "")+".ttf",size*scale)
        pen.text((scale*x,scale*y),s,font=font,fill=c,anchor=anchor)
    def line(pts,c=grid,w=1):
        pen.line([(round(scale*x),round(scale*y)) for x,y in pts],fill=c,width=w*scale)
    def dot(x,y,c,r=6):
        pen.ellipse(((x-r)*scale,(y-r)*scale,(x+r)*scale,(y+r)*scale),fill=c)

    def bar(x,y,w,h,c):
        pen.rectangle((scale*x,scale*y,scale*(x+w),scale*(y+h)),fill=c)


    label(50,40,"PRIMON    /    PICARD TRANSFER                                      ONE RESIDUE CLASS",16,green,True)
    label(48,92,"Can one class reveal a missing Gaussian prime?",38,ink,True)
    label(50,143,"Two reflected waves in the certified spectral window near 64.45548. The reader keeps indices equal to 1 modulo b.",18,sub)
    line([(50,177),(1270,177)])
    label(50,213,"b = 3 + 2i      /      norm 13",24,ink,True)
    label(855,212,"Branch +",17,green,True)
    label(1058,212,"Branch -",17,blue,True)
    rows = {tuple(r["b"]+[r["power"],r["branch"]]):r for r in data["rows"]}
    def endpoints(power,w):
        return [x/S for x in rows[3,2,power,w]["real"]]
    def panel(y,low,high,k):
        def axis(v):
            return 317+880*(v-low)/(high-low)
        label(51,y-3,"Prime" if k==1 else "Prime square",22,ink,True)
        label(51,y+29,"Separated" if k==1 else "Small overlap",18,green if k==1 else red,True)
        for i in range(5):
            v = low+(high-low)*i/4
            x = axis(v)
            line([(x,y-38),(x,y+57)])
            label(x,y+80,f"{v:.3f}",16,sub,False,"mm")
        for w,c in [(1,green),(-1,blue)]:
            l,r = endpoints(k,w)
            a,b = axis(l),axis(r)
            Y = y+9-17*w
            line([(a,Y),(b,Y)],c,7)
            for x in a,b:
                line([(x,Y-10),(x,Y+10)],c,3)
            dot((a+b)/2,Y,c,8)
        if k==2:
            a = axis(endpoints(k,1)[0])
            b = axis(endpoints(k,-1)[1])
            bar(a,y-37,max(3,b-a),94,red)
    panel(293,-1.264,-1.248,1)
    panel(474,.554,.602,2)
    label(50,612,"The square intervals overlap by 0.000177. The prime intervals have a gap of 0.006148.",19,ink,True)
    line([(50,650),(1270,650)])
    label(50,689,"Both split primes and their conjugates",23,ink,True)
    items=[("16 / 16","coefficients within 0.03"),("8 / 8","determinants include 1"),
           (f'{proof["projected"]:,}',"projected readings"),(f'{proof["underlying"]:,}',"wave values before reuse")]
    for i,(n,cap) in enumerate(items):
        x = 54+305*i
        label(x,755,n,34,green,True)
        label(x,800,cap,17,sub)
    line([(50,840),(1270,840)])
    label(50,880,"Full spatial waves generate the restricted samples. The count measures the reader's access, not independent sources.",17,sub)
    out = BytesIO()
    im.save(out,format="PNG")
    return out.getvalue()


if __name__=="__main__":
    image = render()
    if sys.argv[1:]==["--check"]:
        if Path("PICARD.png").read_bytes()!=image:
            raise ValueError("plot drift")
    elif len(sys.argv)==1:
        with Path("PICARD.png").open("wb") as out:
            out.write(image)
    else:
        raise ValueError("usage [--check]")
