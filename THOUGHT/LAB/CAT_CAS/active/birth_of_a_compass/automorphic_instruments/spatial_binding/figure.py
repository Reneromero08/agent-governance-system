"""Draw all 27 divisors and their visibility under both masks and reflection.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: choose a shared spatial measurement to challenge crossed gas records
OFF-FRAME: supplied copy model, local Hecke rule and coherent spatial projection
"""
from pathlib import Path
import sys,json
from PIL import Image,ImageFont,ImageDraw
from io import BytesIO


def draw():
    data=json.loads(Path("dimensions.json").read_text())
    runs=[r for r in data["results"] if r["H"]==105]
    if [r["probes"] for r in runs]!=[[15,105],[15]]:
        raise ValueError("support")
    ink="#132840"
    sea="#006657"
    red="#ac3926"
    smoke="#485d72"
    blue="#245b8a"
    faint="#d1dbe4"
    paper="#fafbf9"
    img=Image.new("RGB",(1510,946),paper)
    g=ImageDraw.Draw(img)
    def label(x,y,msg,size=23,col=ink,b=False,a="lm"):
        path="/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf"
        g.text((x,y),msg,fill=col,font=ImageFont.truetype(path,size),anchor=a)
    label(50,43,"PRIMON    /    THE GEOMETRY OF KNOWABILITY                                     TWO MASKS     \u00b7     ONE REFLECTION",18,sea,True)
    label(47,104,"Where can a wave hide from both observers?",48,ink,True)
    label(50,166,"Each tile is a dilation h dividing 105\u00b2. Read right to multiply by 3, up to multiply by 5 and across panels by 7.",24,smoke)
    g.line((50,204,1460,204),fill=faint,width=2)
    tiles=[]
    for j,txt in enumerate(["Seen by at least one gas","Recovered by reflection","Hidden from both"]):
        x=[56,578,1111][j]
        g.rectangle((x,230,x+25,255),fill=(blue,sea,red)[j])
        label(x+39,242,txt,22,(blue,sea,red)[j],True)
    for i,caption in enumerate(["No factor of 7","One factor of 7","Two factors of 7"]):
        cx=275+i*480
        label(cx,307,caption,23,ink,True,"mm")
        for a in range(3):
            for b in range(3):
                h=3**a*5**b*7**i
                x=cx+(a-1)*143
                y=476+(1-b)*92
                c=0 if h%15 else 1 if (105**2//h)%15 else 2
                if c==2:
                    tiles.append(h)
                g.rounded_rectangle((x-67,y-42,x+67,y+42),radius=8,
                                    fill=("#e5eef7","#d3eee5",red)[c])
                label(x,y,f"{h:,}",28,("white" if c==2 else (blue,sea)[c]),True,"mm")
    if tiles!=[15,105,735]:
        raise ValueError("tiles")
    for i in (0,1):
        label(515+i*480,475,"\u00d7 7",20,smoke,True,"mm")
    label(755,661,"Reflection sends h to 11,025 / h. It exchanges 15 and 735, and sends 105 back to itself.",26,ink,True,"mm")
    g.line((50,708,1460,708),fill=faint,width=2)
    for i,(title,desc,cost) in enumerate([
            ("Positive reflection","15 and 735 agree. The middle value is free.","2 unknowns    /    2 extra gas readings"),
            ("Negative reflection","15 and 735 are opposites. The middle is zero.","1 unknown    /    1 extra gas reading")]):
        x=57+715*i
        label(x,758,title,28,ink,True)
        label(x,804,desc,23,smoke)
        label(x,846,cost,24,sea,True)
    label(55,910,"Known base and scale, real dilation weights, masks at 3 and 5. Extra readings use the mask at 2 on the critical line.",20,smoke)
    data=BytesIO()
    img.save(data,format="PNG")
    return data.getvalue()


if __name__=="__main__":
    out=draw()
    dest=Path("REFLECTION.png")
    if sys.argv[1:]==["--check"]:
        if dest.read_bytes()!=out:
            raise ValueError("image drift")
    elif not sys.argv[1:]:
        with dest.open("xb") as f:
            f.write(out)
    else:
        raise ValueError("args")
