"""Show the orientation test and the two residue filters.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: observe dual coefficients from a finite complex gas panel
OFF-FRAME: theory with supplied weight, single prime mask and two local types
"""
from io import BytesIO
import json
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont


def render():
    data = json.loads(Path("score.json").read_bytes())
    proof = json.loads(Path("split.json").read_bytes())
    S = data["scale"]
    scale = 2
    im = Image.new("RGB",(1320*scale,1010*scale),"#FAFAF7")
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

    label(50,41,"PRIMON     /     COMPLEX GAS                                     MODULAR REFLECTION",16,green,True)
    label(48,94,"One residue class carries the prime response",38,ink,True)
    unique = len({(r["weight"],r["p"] if r["sign"] else 1,r["source_index"]) for r in data["records"]})
    label(50,145,f"The determinant left two phases. Reflection separated them in all 56 records, from {unique} distinct source forms.",19,sub)
    line([(50,178),(1270,178)])
    label(50,213,"1    First coefficient after reflection",23,ink,True)
    label(728,213,"Correct phase",17,green,True)
    label(981,213,"Other phase",17,red,True)
    for p,y in ((5,282),(7,357)):
        rows = [r for r in data["records"] if r["p"]==p]
        label(50,y,f"p = {p}",20,ink,True)
        label(144,y,f"{len(rows)} records",16,sub)
        line([(315,y),(1225,y)])
        for keep,color in ((True,green),(False,red)):
            x = [q["unit"][0]/S for r in rows for q in r["candidates"] if q["viable"]==keep]
            a = sum(x)/len(x)
            if max(x)-min(x)>1e-5:
                raise ValueError("phase scatter")
            dot(770+455*a,y,color,8)
            label(770+455*a,y-21,f"1/{p}" if keep else f"{a:+.0f}",17,color,True,"mm")
    label(315,390,"-1",16,sub,False,"mm")
    label(770,390,"0",16,sub,False,"mm")
    label(1225,390,"+1",16,sub,False,"mm")
    line([(50,422),(1270,422)])
    label(50,460,"2    What each half can tell us",23,ink,True)
    label(54,511,"Indices modulo 7",16,sub,True)
    label(407,511,"Combination",16,sub,True)
    label(655,511,"Prime response",16,sub,True)
    label(953,511,"Phase choice",16,sub,True)
    for y,ids,side,col in [(564,(1,2,4),1,green),(649,(3,5,6),-1,blue)]:
        for j in range(7):
            c = col if j in ids else grid
            dot(72+43*j,y,c,18)
            label(72+43*j,y,str(j),16,"white" if j in ids else ink,True,"mm")
        label(407,y,"Sum" if side==1 else "Difference",20,col,True)
        label(655,y,f'{proof["checked"]//2} / 56 checked',20,col,True)
        label(953,y,"Unobservable" if side==1 else "Recovered",20,col,True)
    line([(50,704),(1270,704)])
    rays = json.loads(Path("rays.json").read_bytes())
    if rays["digest"]!=data["gas_hash"] or any(r["first"]!=a["sign"] for r,a in
                                                zip(rays["answers"],data["records"],strict=True)):
        raise ValueError("ray audit")
    label(50,743,"3    Keep only class 1 after locating the missing prime",23,ink,True)
    for j in range(7):
        dot(72+43*j,815,green if j==1 else grid,18)
        label(72+43*j,815,str(j),16,"white" if j==1 else ink,True,"mm")
    label(407,815,"Single class",20,green,True)
    label(655,815,"56 / 56 checked",20,green,True)
    label(953,815,"Unobservable",20,green,True)
    line([(50,867),(1270,867)])
    label(50,911,"Residue example at 7. Totals include both primes. All filters use the same gas panel.",18,ink)
    label(50,952,"Each record uses 7,167 complex values. The filters separate coefficient classes after acquisition.",17,sub)
    out = BytesIO()
    im.save(out,format="PNG")
    return out.getvalue()


if __name__=="__main__":
    image = render()
    if sys.argv[1:]==["--check"]:
        if Path("GAS.png").read_bytes()!=image:
            raise ValueError("plot drift")
    elif len(sys.argv)==1:
        with Path("GAS.png").open("wb") as out:
            out.write(image)
    else:
        raise ValueError("usage [--check]")
