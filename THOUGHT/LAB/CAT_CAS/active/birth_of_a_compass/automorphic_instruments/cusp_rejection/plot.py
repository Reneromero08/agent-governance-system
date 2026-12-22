"""Plot independent gas clearance and the spatial test for all six panels.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error gate.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rejection by a second cusp on primitive twists
OFF-FRAME: theory with supplied character and old family, held-out primitive sources
"""
from io import BytesIO
import json
from math import log2
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont


def render():
    data = json.loads(Path("readings.json").read_bytes())
    proof = json.loads(Path("audit.json").read_bytes())
    S = data["scale"]
    scale = 2
    im = Image.new("RGB",(1320*scale,800*scale),"#FAFAF7")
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
    def gas(x):
        return 116+(log2(x)+2)*79
    def wave(x):
        return 738+1530*(x-1.2)
    label(52,37,"PRIMON   /   CHALLENGING THE WHOLE CATALOGUE",15,green,True)
    label(51,90,"A quarter-period shift exposed all 27 outsiders",40,ink,True)
    label(53,142,"All 60 waves matched a seven-reading record. The new measurement exposed a difference in their arithmetic before the twist.",18,sub)
    label(53,202,"Full gas value",23,ink,True)
    label(690,202,"Shifted spatial reading",23,ink,True)
    label(53,239,"Nearest catalogue distance / twice the measurement error",16,sub)
    label(690,239,"Largest member and smallest outsider by absolute value",16,sub)
    line([(643,187),(643,699)])
    for t in (.25,.5,1,2,4,8,16):
        x = gas(t)
        line([(x,280),(x,631)],red if t==1 else grid,2 if t==1 else 1)
        label(x,655,str(t),15,red if t==1 else sub,t==1,"mm")
    for t in (1.2,1.25,1.3,1.35,1.4,1.45,1.5):
        x = wave(t)
        line([(x,280),(x,631)],ink if t==1.45 else grid,2 if t==1.45 else 1)
        label(x,655,f"{t:.2f}",15,ink if t==1.45 else sub,t==1.45,"mm")
    for j,(p,h) in enumerate(zip(data["panels"],proof["panels"],strict=True)):
        y = 305+60*j
        cat = [q for q in p["rows"] if not q["sign"]]
        test = [q for q in p["rows"] if q["sign"]]
        for x in (56,679):
            label(x,y,str(p["k"]),17,ink,True)
        def val(q):
            return complex(*[sum(pair)/(2*S) for pair in q["gas"]])
        for i,(q,hits) in enumerate(zip(test,h["overlaps"],strict=True)):
            d = min(abs(val(q)-val(c)) for c in cat)*2**(p["bits"]-1)
            dot(gas(d),y+6*(i-(len(test)-1)/2),red if hits else blue)
        def obs(q):
            return abs(sum(q["reading"])/(2*S))
        for v,c in ((max(map(obs,cat)),green),(min(map(obs,test)),blue)):
            line([(wave(v-1/64),y),(wave(v+1/64),y)],c,4)
            dot(wave(v),y,c,7)
    label(56,695,"Red marks the four unavoidable overlaps.",17,red,True)
    label(690,695,"Green = catalogue     Purple = outsider     Cutoff = 1.45",16,ink,True)
    line([(53,727),(1266,727)])
    label(53,757,"Rows show weights. Gas points are staggered for visibility. Spatial bars allow error of 1/64 after normalization.",16,sub)
    out = BytesIO()
    im.save(out,format="PNG")
    return out.getvalue()


if __name__=="__main__":
    image = render()
    if sys.argv[1:]==["--check"]:
        if Path("REJECTION.png").read_bytes()!=image:
            raise ValueError("plot drift")
    elif len(sys.argv)==1:
        with Path("REJECTION.png").open("xb") as out:
            out.write(image)
    else:
        raise ValueError("usage [--check]")
