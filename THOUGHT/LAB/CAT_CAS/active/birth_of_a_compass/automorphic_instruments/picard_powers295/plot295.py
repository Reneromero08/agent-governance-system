"""Plot held-out coefficients, the two controls and a separate spatial check.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh plot295.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict withheld prime powers from square-free odd modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new numerical Picard candidates on 54.15 <= r < 56.15
OFF-FRAME: numerical parity transfer and a conditional Mellin continuation
"""
from io import BytesIO
from pathlib import Path
from math import log10
import json
import sys
from PIL import Image,ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"one_digit"))
from design282 import check
from plot284 import font


def draw():
    odd,even,score,bridge = (json.loads(Path(k+"295.json").read_bytes())
                             for k in ("odd","even","score","bridge"))
    s = score["summary"]
    check(s["complete"]==s["located"]==15,"panel")
    bg,ink,gray,teal,blue,red,pale = "#fbfaf5","#132f43","#425c6b","#006d60","#305b91","#b5451c","#d5dfdf"
    image = Image.new("RGB",(2480,1840),bg)
    d = ImageDraw.Draw(image)
    def txt(x,y,t,n=16,b=False,c=ink,anchor="lm"):
        d.text((2*x,2*y),t,font=font(n,b),anchor=anchor,fill=c)
    def line(x,y,u,v,c=pale,w=1):
        d.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)
    def dot(x,y,c,r=5):
        d.ellipse((2*(x-r),2*(y-r),2*(x+r),2*(y+r)),fill=c,outline=bg,width=1)
    txt(45,34,"PRIMON    /    STUDY 295                                   15 NEW PICARD CANDIDATES    /    54.15 TO 56.15",15,True,teal)
    txt(45,87,"Square-free inputs predicted all 120 prime powers",34,True)
    txt(45,134,"Forecasts used the odd wave. A separate even-wave fit supplied the answers at the same spectral locations.",18,False,gray)
    txt(49,189,"Measured coefficient",17,True)
    def xx(x):
        return 325+75*x
    def yy(y):
        return 445-75*y
    for a in range(-3,4):
        line(xx(a),220,xx(a),670)
        line(100,yy(a),550,yy(a))
        txt(80,yy(a),str(a),14,False,gray,"rm")
        txt(xx(a),693,str(a),14,False,gray,"mm")
    line(100,670,550,220,ink,2)
    data = []
    for o,e in zip(odd["rows"],even["rows"],strict=True):
        for (_,k),x,y in zip(odd["targets"],o["fits"][0]["values"],e["fits"][0]["values"],strict=True):
            data.append((k,x,y))
    for k,x,y in sorted(data):
        dot(xx(x),yy(y),{2:teal,3:blue,4:red,5:red}[k],5)
    txt(325,730,"Forecast coefficient",17,True,ink,"mm")
    for x,t,c in [(81,"Squares",teal),(228,"Cubes",blue),(362,"Powers 4 and 5",red)]:
        dot(x,772,c,6)
        txt(x+14,772,t,16,True,c)
    txt(621,190,"Which random models also pass?",24,True)
    txt(621,235,"Total squared error across squares and cubes",16,False,gray)
    def logx(v):
        return 652+541*(log10(v)+30)/33
    for exponent in [-30,-20,-10,0]:
        line(logx(10**exponent),281,logx(10**exponent),466)
        txt(logx(10**exponent),485,"1" if exponent==0 else f"1e{exponent}",14,False,gray,"mm")
    rng = s["random"]
    for j,(name,val,c) in enumerate([("Picard candidates",rng["loss"],teal),
            ("Random rotations   /   median",rng["rotation_median"],red),
            ("Random SU(2) + Hecke rule   /   median",rng["compatible_median"],blue)]):
        y = 280+73*j
        txt(621,y,name,16,True,c)
        txt(1195,y,f"{val:.2e}",16,True,c,"rm")
        line(652,y+27,1193,y+27,pale,2)
        dot(logx(val),y+27,c,8)
    txt(621,553,"Whole-wave check at s = 1/2 + i",23,True)
    txt(621,598,"Error in the transformed Mellin integral, 15 levels",16,False,gray)
    for j,(key,name,c) in enumerate([("error","All 31 terms",teal),("omission_error","Omit the middle five",red)]):
        y = 646+j*70
        a = [v[key] for v in bridge["rows"]]
        txt(621,y,name,16,True,c)
        txt(1195,y,f"{min(a):.2e} to {max(a):.2e}",16,True,c,"rm")
        line(650,y+26,1192,y+26,pale,2)
        for v in a:
            dot(650+540*(log10(v)+15)/16,y+26,c,5)
    txt(621,778,"Both error plots use log scales. Smaller is better.",15,False,gray)
    line(45,820,1195,820)
    txt(45,864,"The recurrence predicts the unseen terms even with random local weights. The Mellin check is numerical.",17,True)
    buf = BytesIO()
    image.save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    data = draw()
    path = Path("POWERS295.png")
    if sys.argv[1:]==["--write"]:
        with path.open("xb") as f:
            f.write(data)
    check(data==path.read_bytes(),"plot")
