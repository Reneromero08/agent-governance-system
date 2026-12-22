"""Relative phase and the number of new observation points.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer and challenge unmeasured dilation directions across gas and space
OFF-FRAME: one exceptional prime, bounded signed real copies and a quadratic base, gas and spatial oracles
"""
import json,sys,math,cmath
from io import BytesIO
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont


def draw():
    def get(name):
        return json.loads(Path(name+".json").read_text())
    index=get("spin_keys").index([13,12,-1])
    rows=get("spins")[index]
    tally=get("result")
    img=Image.new("RGB",(1510,991),"#f6fafb")
    g=ImageDraw.Draw(img)
    navy="#112e42"
    blue="#375a88"
    green="#007161"
    red="#ab4923"
    gray="#455e72"
    rule="#cfdde2"
    def text(x,y,t,n=22,c=navy,b=False,a="lm"):
        name="/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf"
        g.text((x,y),t,font=ImageFont.truetype(name,n),fill=c,anchor=a)
    text(55,44,"PRIMON    /    TWO TESTS OF HIDDEN STRUCTURE",19,green,True)
    text(54,105,"The relative phase reveals the highest hidden power",47,navy,True)
    text(55,165,"This wave contains dilations through the twelfth power of 13. Follow the phase over one period of each prime.",23,gray)
    def trace(i,j):
        points=[(complex(*row[0])/complex(*row[j]))**2 for row in rows[i]]
        path=[0.]
        for v,w in zip(points,points[1:]):
            path.append(path[-1]+cmath.phase(w/v)/(2*math.pi))
        return path
    for a,(left,index,p,top) in enumerate([(54,5,13,12),(797,0,2,20)]):
        x=lambda j:left+50+495*j/64
        y=lambda t:540-235*t/top
        text(left,234,"Testing prime "+str(p),28,navy,True)
        text(left+610,234,("12 turns" if p==13 else "0 turns"),25,green,True,"rm")
        for v in (0,top//2,top):
            text(left+29,y(v),str(v),19,gray,False,"rm")
            g.line((x(0),y(v),x(64),y(v)),fill=rule,width=2)
        for j,col in [(2,red if a else blue),(1,green),(3,navy)]:
            vals=trace(index,j)
            g.line([(x(i),y(t)) for i,t in enumerate(vals)],fill=col,width=3)
            g.ellipse((x(64)-6,y(vals[-1])-6,x(64)+6,y(vals[-1])+6),fill=col)
        for j,label in [(0,"Start"),(32,"Half period"),(64,"End")]:
            text(x(j),578,label,18,gray,False,"mm")
        if not a:
            text(left+82,335,"All three agree",20,green,True)
            text(left+82,367,"12.01 to 12.11 turns",19,gray)
        else:
            text(left+86,335,"Misleading reference 13",19,red,True)
            text(left+300,498,"Two agree near zero",19,green,True)
    text(55,636,"Vertical axis shows cumulative turns of the doubled phase difference. Two of three reference primes suffice.",21,gray)
    g.line((55,674,1455,674),fill=rule,width=2)
    text(55,725,"How many new gas points did the Compass request?",30,navy,True)
    text(55,774,"In a separate 75-wave test, a point off the critical line could resolve two real unknowns at once.",22,gray)
    for i,(missing,asked,number) in enumerate(tally["by_count"]):
        x=55+i*355
        text(x,833,str(missing)+" missing",22,gray,True)
        text(x,881,str(asked)+(" point" if asked==1 else " points"),31,green,True)
        text(x,933,str(number)+" waves",21,navy)
    buf=BytesIO()
    img.save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    path=Path("TURNS.png")
    if sys.argv[1:]==["--check"]:
        if path.read_bytes()!=draw():
            raise ValueError("image drift")
    elif not sys.argv[1:]:
        with path.open("xb") as f:
            f.write(draw())
    else:
        raise ValueError("args")
