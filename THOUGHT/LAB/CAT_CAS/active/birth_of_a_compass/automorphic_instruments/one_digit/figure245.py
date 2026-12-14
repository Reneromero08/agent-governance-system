"""Illustrate two actual sender contexts and a held-out public counterexample.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure245.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize shared measurements to schedule a zero-error rank code
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from audit245 import AUDIT
from bound235 import load
from figure241 import Page,TEAL,BLUE,RED,INK,LINE,QUIET,PAPER
from figure242 import rect
from forecast245 import OUT
from grade245 import GRADE
from peel227 import need,save,mode
from train245 import FILE,BUDGET,C,T

LIGHT = "E3EFEA"
WARM = "F7E3DA"
GOLD = "946118"
LIMIT = 2*sum(BUDGET)/(C*T)


def twin_plot():
    a,b = load(AUDIT)["twins"]
    assert a["x_pilot"]==b["x_pilot"]==[3,0,1,2] and a["y_pilot"]==b["y_pilot"]==[0,1,2,3]
    plan = load(OUT)["results"]["nominal"]["panels"]["all"]
    need([a["bits"],b["bits"]]==[0,4] and plan["total"]==21374050,"Different cases")
    p = Page("245    /    THE LEARNED MEASUREMENT",
             "The same ranks can cost zero or four extra bits",
             "Both senders have x-to-pilot ranks 3012 and y-to-pilot ranks 0123. The spacing changes what could go wrong.",1)
    p.text(67,256,"Four readings, measured from the first",23,INK,True)
    p.text(67,288,"Same scale on both lines. The shaded window spans %.7f."%LIMIT,17,QUIET)
    scale = 5000
    start = 88
    for r,y,c,shade,detail in ((a,411,TEAL,LIGHT,"No close triple and no two disjoint close pairs."),
                              (b,612,RED,WARM,"All four fit. The two middle readings nearly coincide.")):
        ids = ", ".join(str(j//2) for j in r["rows"])
        p.text(67,y-66,"Levels "+ids,20,INK,True)
        p.text(752,y-66,str(r["bits"])+" extra bits",20,c,True,1)
        rect(p,start,y-32,scale*LIMIT,64,shade)
        p.line(start+scale*LIMIT,y-32,start+scale*LIMIT,y+32,c,1.6,(4,4))
        p.line(start,y,start+scale*.131,y,QUIET,1.4)
        for j,num in enumerate(r["x"]):
            u = start+scale*(num-r["x"][0])/T
            v = y+(-13 if j%2==0 else 13)
            p.line(u,y,u,v,c,2)
            p.dot(u,v,10,c)
            p.text(u,v+4,str(j+1),12,PAPER,True,.5)
        for d in (0,.04,.08,.12):
            p.text(start+scale*d,y+53,"%.2f"%d,15,QUIET,False,.5)
        p.text(68,y+88,detail,18)
    p.line(794,243,794,711,LINE,1.5)
    p.text(833,256,"All 76 levels",23,INK,True)
    p.text(833,288,"21,374,050 signed quartets per replay",17,QUIET)
    for x,h,align in ((833,"EXTRA BITS",0),(1173,"QUARTETS",1),(1370,"LABELS",1)):
        p.text(x,351,h,16,QUIET,True,align)
    for i in range(5):
        y = 399+51*i
        n = plan["widths"].get(str(i),0)
        col = [TEAL,INK,INK,QUIET,RED][i]
        p.line(833,y-30,1370,y-30,LINE,1.2)
        p.text(836,y,str(i),21,col,True)
        p.text(1173,y,f"{n:,}",21,col,True,1)
        p.text(1370,y,("1","2","3 or 4","-","12")[i],20,col,False,1)
    p.text(833,666,"The code jumps from 4 to 12 labels.",19,INK,True)
    p.text(833,698,"Three bits can name only eight.",18,QUIET)
    p.text(67,796,"The price depends on when the recorder has to decide.",24,TEAL,True)
    p.text(67,843,"Here it sees only x and the error bounds. With all packet lists visible, the second example costs three extra bits.",19)
    return p.png()


def control_plot():
    data = load(AUDIT)["exposed"]
    passive,active = [load(FILE)["fit"][m] for m in ("passive","active")]
    forecasts = load(OUT)["results"]["nominal"]["panels"]
    panel = load(GRADE)["results"]["nominal"]["panels"]["all"]
    n = forecasts["all"]["passive_errors"]["unsafe_contexts"]
    f = next(v for v in passive["atoms"] if v[:4]==[1,-1,0,0])
    lower = sum(a*b for a,b in zip(f[4:],BUDGET))/(C*T)
    gap = (data["x"][1]-data["x"][0])/T
    need(lower<gap<=LIMIT and n==4651 and len(active["rules"])==5,"Changed example")
    p = Page("245    /    THE CONTROL EXPERIMENT",
             "Both rules passed every recorded case",
             "Varying the error allowances during training exposed a rule that could miss alternatives allowed by the public readings.",1)
    p.text(67,259,"A held-out pair near the limit",23,INK,True)
    ids = ", ".join(str(j//2) for j in data["rows"])
    p.text(67,298,"Levels "+ids+". The other pair is safely inside both limits.",17,QUIET)
    p.text(67,356,"First gap in the sorted x readings",17,INK,True)
    sx = lambda x:91+660*(x-.042)/.008
    rect(p,sx(.042),430,sx(lower)-sx(.042),45,"DCE8F3")
    rect(p,sx(lower),430,sx(LIMIT)-sx(lower),45,LIGHT)
    rect(p,sx(LIMIT),430,sx(.050)-sx(LIMIT),45,"EAE8E2")
    p.text((sx(.042)+sx(lower))/2,459,"Both flag",16,BLUE,True,.5)
    p.text((sx(lower)+sx(LIMIT))/2,459,"Active only",16,TEAL,True,.5)
    p.text((sx(LIMIT)+sx(.050))/2,459,"Neither",16,QUIET,True,.5)
    for x,c,tag in ((lower,BLUE,"Passive cutoff"),(LIMIT,TEAL,"Active cutoff")):
        p.line(sx(x),430,sx(x),501,c,2)
        p.text(sx(x),529,tag,16,c,True,.5)
        p.text(sx(x),555,"%.7f"%x,17,c,True,.5)
    p.line(sx(gap),399,sx(gap),429,INK,2)
    p.dot(sx(gap),429,5,INK)
    p.text(sx(gap),388,"Observed %.6f"%gap,18,INK,True,.5)
    p.text(67,618,"The passive rule would send no extra bit.",20,BLUE,True)
    p.text(67,657,"The active rule sends one. It separates 0123 from 1032",18)
    p.text(67,685,"even if both pairs swap under a different legal packet choice.",18)
    p.line(794,242,794,704,LINE,1.5)
    p.text(832,259,"What the tests missed",23,INK,True)
    p.text(832,298,"Each count is per replay, on the same archive.",17,QUIET)
    p.text(1216,362,"PASSIVE",16,BLUE,True,1)
    p.text(1370,362,"ACTIVE",16,TEAL,True,1)
    for j,(label,l,r) in enumerate((("Training mistakes",0,0),
                                   ("Recorded rivals left",panel["grades"]["passive"]["possible"]["total"],0),
                                   ("Unsafe held-out quartets",forecasts["late"]["passive_errors"]["unsafe_contexts"],0),
                                   ("Unsafe quartets overall",n,0))):
        y = 416+59*j
        p.line(832,y-35,1370,y-35,LINE,1.2)
        p.text(832,y,label,18)
        p.text(1216,y,f"{l:,}",20,BLUE,True,1)
        p.text(1370,y,f"{r:,}",20,TEAL,True,1)
    p.text(832,667,"875 simulated changes to the error allowances.",17,INK,True)
    p.text(832,695,"No additional waves or spectral bands.",17,QUIET)
    p.text(67,796,"A gap that matters to a guarantee can stay invisible in every recorded reply.",23,TEAL,True)
    p.text(67,842,"The public model allows the hidden packet centers to vary independently. The archived readings impose further constraints.",18)
    return p.png()


if __name__=="__main__":
    write = mode()
    save("LANGUAGE245.png",twin_plot(),write)
    save("CONTROL245.png",control_plot(),write)
