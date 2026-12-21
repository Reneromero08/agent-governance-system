"""Observed matching sizes and an explicit paired-fault counterexample.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot285.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 attribute a second component with unresolved wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: binary decision on signed synthetic coefficient paths
"""
from io import BytesIO
from pathlib import Path
import json
import sys
from PIL import Image, ImageDraw

from design282 import check
from plot284 import font


def draw():
    score = json.loads(Path("score285.json").read_bytes())
    ex = json.loads(Path("witness285.json").read_bytes())
    bg,ink,gray,teal,rust,pale = "#faf9f4","#142e40","#496171","#00756b","#b24527","#dce8e4"
    image = Image.new("RGB",(2560,1720),bg)
    d = ImageDraw.Draw(image)
    def text(x,y,t,n=16,strong=False,col=ink,anchor="lm"):
        d.text((2*x,2*y),t,font=font(n,strong),fill=col,anchor=anchor)
    def box(x,y,w,h,c):
        d.rectangle((2*x,2*y,2*(x+w)-1,2*(y+h)-1),fill=c)
    def line(x,y,X,Y,c,w=3):
        d.line((2*x,2*y,2*X,2*Y),fill=c,width=2*w)
    text(44,38,"COMPASS     /     STUDY 285                                       76 LEVELS     /     42 COPY FAULTS PER PAIR",16,True,teal)
    text(42,91,"Can we identify the source without naming the wires?",36,True)
    text(44,144,"Each match uses a different reading on each path. The Compass asks whether six of seven can agree in any order.",19,False,gray)
    text(44,206,"1% replay",18,True)
    box(919,182,309,166,"#e4f0eb")
    for k in range(8):
        x = 260+k*130
        text(x,207,str(k),22,True,ink,"mm")
        for y,counts,col in zip((263,315),score["hist"][::-1],(rust,teal)):
            v = counts.get(str(k),0)
            text(x,y,f"{v:,}" if v else "\u2014",21,True,col if v else "#99a6ac","mm")
    text(44,263,"Injection",18,True,rust)
    text(44,315,"Genuine",18,True,teal)
    text(1074,372,"Genuine region",16,True,teal,"mm")
    text(44,373,"Counts across 239,400 replays per class. The columns give the maximum number of matches.",16,False,gray)
    box(44,405,1192,2,pale)
    text(44,450,"When one address can corrupt both paths",25,True)
    text(44,495,"Counterexample within the coefficient bounds for levels 57 and 38",18,False,gray)
    for y,label in ((565,"Main"),(679,"Monitor")):
        text(44,y,label,17,True)
    for i,bits in enumerate(ex["graphs"][1]):
        for j in range(7):
            if bits>>j&1:
                col = teal if ex["graphs"][0][i]>>j&1 else rust
                line(184+i*93,565,184+j*93,679,col,4)
    for i in range(7):
        for y in (565,679):
            x = 184+i*93
            d.ellipse((2*x-40,2*y-40,2*x+40,2*y+40),fill=rust if i==0 else ink)
            text(x,y,str(i),17,True,bg,"mm")
    text(828,549,"4 original matches",21,True,teal)
    text(828,590,"+ 2 manufactured matches",21,True,rust)
    box(828,620,373,2,pale)
    text(828,658,"6 matches pass the test",21,True)
    text(828,696,"The injection can go undetected.",18,False,gray)
    box(0,745,1280,115,ink)
    text(44,783,"One bad monitor wire can create at most one extra match.",24,True,bg)
    text(44,825,"With the main path protected, genuine and injected cases stay separate from 1% to 99% under the archive assumptions.",18,False,pale)
    out = BytesIO()
    image.save(out,format="PNG")
    return out.getvalue()


if __name__=="__main__":
    content = draw()
    dest = Path("MATCH285.png")
    if sys.argv[1:]==["--write"]:
        with dest.open("xb") as f:
            f.write(content)
    else:
        check(sys.argv[1:]==["--check"],"usage")
    check(content==dest.read_bytes(),"replay")
