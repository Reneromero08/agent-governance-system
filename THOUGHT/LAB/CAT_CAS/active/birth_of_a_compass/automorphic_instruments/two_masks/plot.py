"""One crossed pair selected by its two actual masked records.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error observe.py 3 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recovery of a common scale from complementary prime erasures
OFF-FRAME: scalar reflection grammar, integer parameter bounds, critical-line access
"""
from pathlib import Path
from io import BytesIO
from PIL import Image,ImageDraw,ImageFont
import json,sys


def get(file):
    return json.loads(Path(file+".json").read_text())


def draw():
    left,right,key,fit=[get(f) for f in ("clock3","clock5","key","factors")]
    idx={tuple(row[2:]):i for i,row in enumerate(key) if row[:2]==[11,3]}
    a,b,c=idx[0,1],idx[-1,0],idx[-1,1]
    if left[a]!=left[c] or right[b]!=right[c]:
        raise ValueError("example")
    navy="#13283e"
    muted="#496073"
    blue="#005b87"
    green="#006953"
    red="#a73824"
    white="#ffffff"
    img=Image.new("RGB",(1380,838),"#f7f9fb")
    p=ImageDraw.Draw(img)
    def text(x,y,s,size=23,ink=navy,bold=False,anchor="lm"):
        font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+
                                ("-Bold" if bold else "")+".ttf",size)
        p.text((x,y),s,font=font,fill=ink,anchor=anchor)
    text(55,47,"PRIMON    /    TWO OBSERVERS    /    BASE SCALE 11",18,blue,True)
    text(55,108,"Two real readings can describe a third wave",47,navy,True)
    text(56,166,"Each cell is a genuine wave. The row and column show which copies were added or subtracted.",24,muted)
    p.line((55,207,1325,207),fill="#c5d1db",width=2)
    text(454,250,"Observer B sees the copy at 3",23,green,True,"mm")
    order=[-1,0,1]
    for j,h in enumerate(["subtract","absent","add"]):
        text(236+176*j,303,h,21,green,False,"mm")
    for i,v in enumerate([1,0,-1]):
        text(54,385+129*i,["add","absent","subtract"][i],21,blue)
        for j,u in enumerate(order):
            x,y=153+176*j,328+129*i
            val=fit[idx[u,v]]
            active=idx[u,v] in (a,b,c)
            shade=red if i==j==0 else blue if i==0 else green if j==0 else muted
            bg=shade if active else "#e1eef6" if i==0 else "#dfefea" if j==0 else "#e9edf2"
            p.rounded_rectangle((x,y,x+165,y+115),radius=10,fill=bg)
            ink=white if active else shade
            text(x+82,y+43,str(val["d"]),36,ink,True,"mm")
            name={a:"A",b:"B",c:"C"}.get(idx[u,v])
            label=("Wave "+name+"   " if name else "sign   ")+("+" if val["sign"]==1 else "\u2212")
            text(x+82,y+86,label,18,ink,False,"mm")
    text(55,744,"Observer A sees the copy at 5",23,blue,True)
    for i,(title,body,color) in enumerate([
        ("A   /   scale 55",["Hides multiples of 3. Its readings","match every cell in the top row."],blue),
        ("B   /   scale 33",["Hides multiples of 5. Its readings","match every cell in the left column."],green),
        ("C   /   scale 165",["The row and column meet here.","Both records match this third wave","exactly, even at infinite precision."],red)]):
        y=264+156*i
        p.line((743,y-12,743,y+88),fill=color,width=5)
        text(768,y,title,26,color,True)
        for j,line in enumerate(body):
            text(768,y+42+j*32,line,23,navy)
    text(768,744,"Numbers give the reflection scale.",21,muted)
    text(55,801,"54 waves   /   2,916 ordered pairings   /   216 pairings reproduced a third wave",19,muted)
    out=BytesIO()
    img.save(out,format="PNG")
    return out.getvalue()


if __name__=="__main__":
    data=draw()
    path=Path("PAIRING.png")
    if sys.argv[1:]==["--check"]:
        if path.read_bytes()!=data:
            raise ValueError("chart drift")
    elif not sys.argv[1:]:
        with path.open("xb") as f:
            f.write(data)
    else:
        raise ValueError("args")
