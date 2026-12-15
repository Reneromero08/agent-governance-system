"""Draw all conditional intervals with an expanded view of the nearest gap.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify269.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test for any globally compatible Picard wave in a log-magnitude packet
BRANCH_STATUS: OPEN
OFF_MOONSHOT: odd spatial inversion on the 76 archived levels with movable low weights
OFF-FRAME: tests compatibility without identifying a physical state
"""
from functools import cache
from io import BytesIO
from PIL import Image,ImageDraw,ImageFont
from grade254 import load
from peel227 import save,mode,need


def render():
    x=load("grade269.json")
    u=x["unit"]
    panel=x["infinite"]
    obs=sum(panel["verdicts"][7]["reading"])/(2*u)
    bars=[(a/u,b/u,(s+t)/(2*u),i) for i,((a,b),(s,t)) in
          enumerate(zip(panel["bounds"],x["controls"]["contrast"],strict=True))]
    bars.sort(key=lambda t:t[2])
    near=[r for r in bars if r[1]>-.027 and r[0]<.027]
    unique=sum(sum(a<=v<=b for _,_,v,_ in bars)==1 for a,b,_,_ in bars)
    need(unique==41,"Full-tail interval count")
    need(len(near)==6 and len(bars)==76 and all(a<=v<=b and (obs<a or obs>b)
          for a,b,v,i in bars),"Unexpected geometry")
    ink,slate="#142d42","#466175"
    green,teal,red="#007569","#479E9B","#B64615"
    paper,rule,quiet="#F6FAF9","#D7E3E3","#E7F3F0"
    im=Image.new("RGB",(3200,2060),paper)
    draw=ImageDraw.Draw(im)
    @cache
    def font(size,b):
        face="DejaVuSans"+("-Bold" if b else "")
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/"+face+".ttf",2*size)
    def label(xx,y,t,size=21,c=ink,b=False,a="la"):
        draw.text((2*xx,2*y),t,font=font(size,b),fill=c,anchor=a)
    def line(x,y,X,Y,c,w=1):
        draw.line((2*x,2*y,2*X,2*Y),fill=c,width=round(2*w))
    def box(x,y,X,Y,c,r=0):
        draw.rounded_rectangle((2*x,2*y,2*X,2*Y),radius=2*r,fill=c)
    def dot(x,y,r,c):
        draw.ellipse((2*(x-r),2*(y-r),2*(x+r),2*(y+r)),fill=c)
    label(56,27,"COMPASS     /     STUDY 269",20,green,True)
    label(1544,27,"PICARD WAVES     /     76 LEVELS     /     ORDER 64",20,green,True,"ra")
    label(54,66,"Two readings rule out the synthetic packet",49,ink,True)
    label(56,138,"Each interval allows the lower weights to change and includes the entire bounded tail.",25,slate)
    line(60,210,111,210,teal,6)
    label(126,210,"Allowed log difference",21,ink,False,"lm")
    dot(468,210,6,ink)
    label(489,210,"Archived fit",21,ink,False,"lm")
    line(744,198,744,222,red,4)
    label(761,210,"Synthetic packet",21,ink,False,"lm")
    label(1544,210,"Time indices 0 and 113",21,slate,True,"rm")
    box(45,248,757,867,"white",21)
    box(778,248,1555,867,"white",21)
    label(77,273,"All 76 spectral levels",27,ink,True)
    label(78,316,"Sorted by the archived log difference",19,slate)
    label(810,273,"The six nearest intervals",27,ink,True)
    label(811,316,"The closest one still misses by 0.00784.",19,slate)
    X=lambda a:87+(a+.4)*635/.75
    Y=lambda a:919+(a+.03)*593/.06
    for j in range(-4,4):
        xx=X(j/10)
        line(xx,371,xx,789,rule)
        label(xx,808,format(j/10,".1f"),17,slate,False,"ma")
    for k,(a,b,v,i) in enumerate(bars):
        y=373+5.48*k
        line(X(a),y,X(b),y,teal,3)
        dot(X(v),y,1.95,ink)
    line(X(obs),365,X(obs),789,red,2.5)
    for j in range(-3,4):
        xx=Y(j/100)
        line(xx,385,xx,789,rule)
        label(xx,808,format(j/100,".2f"),17,slate,False,"ma")
    label(Y(obs),363,format(obs,".6f"),19,red,True,"ma")
    for k,(a,b,v,i) in enumerate(near):
        y=416+67*k
        label(811,y,"ID "+str(i),18,slate,True,"lm")
        line(Y(a),y,Y(b),y,teal,8)
        dot(Y(v),y,6,ink)
    line(Y(obs),392,Y(obs),789,red,3)
    a=Y(max(b for _,b,_,i in bars if b<obs))
    line(a,483,a,518,slate)
    line(a,516,Y(obs),516,slate,2)
    line(Y(obs),508,Y(obs),523,red,2)
    label((a+Y(obs))/2,523,"0.00784",16,ink,True,"ma")
    box(46,889,1554,966,quiet,15)
    label(74,916,"76 / 76 archived fits kept",22,green,True)
    label(590,916,"41 / 76 uniquely matched",22,green,True)
    label(1110,916,"0 / 76 synthetic matches",22,red,True)
    label(55,986,"Retrospective test at each seed within 0.0000001. Passing a necessary test leaves existence open.",19,slate)
    out=BytesIO()
    im.resize((1600,1030),Image.Resampling.LANCZOS).save(out,format="PNG")
    return out.getvalue()


if __name__=="__main__":
    save("PAIR269.png",render(),mode())
