"""A deceptive consensus and the diameter of each requested quantity.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error reader.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the reflection law with no trusted list of clean masks
OFF-FRAME: integer scale ceiling, scalar completion, local independence outside the scale
"""
from pathlib import Path
import json,sys,math
from PIL import Image,ImageFont,ImageDraw
from io import BytesIO


def draw():
    rows=json.loads(Path("diameters.json").read_text())
    run=json.loads(Path("results.json").read_text())
    path=next(h for d,h in run["examples"] if d==420)
    case=max(rows,key=lambda r:r["angles"][0])
    if case["state"]!=[28,0,11,420,-1] or case["coordinate"]!=20:
        raise ValueError("witness")
    navy="#122c44"
    blue="#255c89"
    sea="#007260"
    red="#b24729"
    gray="#526678"
    rule="#d1dde4"
    white="#ffffff"
    img=Image.new("RGB",(1500,1030),"#f7f9fb")
    g=ImageDraw.Draw(img)
    def label(x,y,msg,size=23,col=navy,b=False,a="lm"):
        path="/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf"
        g.text((x,y),msg,fill=col,font=ImageFont.truetype(path,size),anchor=a)
    label(55,42,"PRIMON     /     BLIND REFLECTION                                      TWO TESTS AT SCALE 420",20,sea,True)
    label(52,102,"Four masks agree. The fifth rules them out.",50,navy,True)
    label(55,164,"Each mask deletes multiples of one prime. The first four hide the entire copy at 420. Mask 11 retains it.",24,gray)
    g.line((55,202,1445,202),fill=rule,width=2)
    for j,txt in enumerate(["Prime removed","Apparent scale","Laws still possible"]):
        label(55,254+j*63,txt,23,gray)
    for i,(p,(_,d),n) in enumerate(path):
        x=446+218*i
        g.rounded_rectangle((x-91,222,x+91,410),radius=10,fill=("#e1f0ec" if i==4 else white))
        label(x,254,str(p),24,navy,True,"mm")
        label(x,317,str(d),35,sea if i==4 else red,True,"mm")
        label(x,380,f"{n:,}",25,navy,False,"mm")
    label(55,448,"Of the 25 survivors after mask 7, one has scale 1. The other 24 have scale 210 or 420 at twelve possible weights.",21,gray)
    g.line((55,484,1445,484),fill=rule,width=2)
    label(55,535,"The old readings kept more information than the fit used",37,navy,True)
    label(55,583,"Upper bounds on how far two compatible answers can differ, once the discrete law is known. Smaller is better.",22,gray)
    for x,col,msg in [(58,sea,"17 original readings"),(442,red,"11 later readings alone")]:
        g.ellipse((x,622,x+18,640),fill=col)
        label(x+30,631,msg,22,col,True)
    label(1440,631,"Weight 28   /   negative copy sign",21,gray,False,"rm")
    def xat(v):
        return 348+(v+20)*59
    for power in range(-20,-1,2):
        x=xat(power)
        g.line((x,675,x,890),fill=rule,width=2)
        label(x,918,"10^"+str(power),18,gray,False,"mm")
    for j,msg in enumerate(["Dilation weights","Complex L-value","Spatial wave"]):
        y=714+72*j
        label(55,y,msg,23,navy,True)
        xs=[xat(math.log10(case[key][j])) for key in ("initial","angles")]
        g.line((xs[0],y,xs[1],y),fill="#aabfce",width=5)
        for x,col in zip(xs,(sea,red)):
            g.ellipse((x-10,y-10,x+10,y+10),fill=col)
    label(55,980,"The lower chart is a retrospective calculation using measurement equations only. The original scores stand.",21,gray)
    buf=BytesIO()
    img.save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    target=Path("MASKS.png")
    raw=draw()
    if sys.argv[1:]==["--check"]:
        if raw!=target.read_bytes():
            raise ValueError("image drift")
    elif not sys.argv[1:]:
        with target.open("xb") as f:
            f.write(raw)
    else:
        raise ValueError("args")
