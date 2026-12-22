"""Plot the spectral separation and the exact depleted dimensions.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error learn.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a deleted local trace from calibrated wave returns
OFF-FRAME: theory with supplied Hecke recurrence, dilation and inversion grammar
"""
from io import BytesIO
import json
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont


def render():
    data = json.loads(Path("results.json").read_bytes())
    proof = json.loads(Path("projectors.json").read_bytes())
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

    def bar(x,y,w,h,c):
        pen.rectangle((scale*x,scale*y,scale*(x+w),scale*(y+h)),fill=c)
    def X(t):
        return 688+525*t
    label(50,38,"PRIMON    /    GLOBAL COMPATIBILITY                                         SPATIAL RETURN",16,green,True)
    label(48,92,"What survives deleting a prime?",42,ink,True)
    label(50,142,"Five hidden phase patterns led to three return spectra. Repeated masks and sites coincide.",20,sub)
    label(50,205,"Prime",16,sub,True)
    label(360,205,"Level-one range",17,green,True)
    label(850,205,"Prime-level newforms",17,blue,True)
    for p,y in zip((2,3,5),(263,340,417)):
        a = (1-1/p)*2/p**0.5
        label(60,y,str(p),24,ink,True)
        line([(X(-1),y),(X(1),y)])
        bar(X(-a),y-14,1050*a,28,"#D0EAE3")
        selected = [r for r in data["rows"] if r["mask"]=={2:2,3:0,5:1}[p]]
        for r in selected:
            v = r["sites"][0]["real"]/S
            if not r["sign"]:
                dot(X(v),y+(-6 if r["k"]==24 else 6),green,6)
        for w in (-1,1):
            count = sum(r["sign"]==w for r in selected)
            x = X(w*(1-1/p**2))
            dot(x,y,blue,8)
            label(x,y-23,"x "+str(count),15,blue,True,"mm")
    for v in (-1,-.5,0,.5,1):
        label(X(v),457,f"{v:g}",16,sub,False,"mm")
    label(50,493,"Horizontal position gives the returned multiplier. Green dots show the five level-one forms. Purple counts include both weights.",16,sub)
    line([(50,524),(1270,524)])
    label(50,564,"Exact separation of mixtures",25,ink,True)
    label(50,602,"Dimensions across six spaces at weights 24 and 36",17,sub)
    x = 50
    for key,title,color in (("old","Level one",green),("plus","Sign +",blue),("minus","Sign -","#7865BB"),("kernel","Invisible",sub)):
        n = sum(row[key] for row in proof)
        bar(x,635,n*20-3,51,color)
        label(x+n*10,660,title+"   "+str(n),18,"white",True,"mm")
        x += n*20
    label(50,740,"44 visible dimensions separate by a polynomial in the return operator. The other 15 vanish before any measurement.",18,ink)
    out = BytesIO()
    im.save(out,format="PNG")
    return out.getvalue()


if __name__=="__main__":
    image = render()
    if sys.argv[1:]==["--check"]:
        if Path("RETURN.png").read_bytes()!=image:
            raise ValueError("plot drift")
    elif len(sys.argv)==1:
        with Path("RETURN.png").open("xb") as out:
            out.write(image)
    else:
        raise ValueError("usage [--check]")
