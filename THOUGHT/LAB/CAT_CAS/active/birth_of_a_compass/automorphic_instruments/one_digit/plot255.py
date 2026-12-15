"""Visualize the two exceptions and the seven targets requiring five channels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from io import BytesIO
from math import floor, ceil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle
from grade255 import load
from peel227 import mode,save,need

INK = "#112F46"
TEAL = "#007B71"
GOLD = "#AC6005"
RED = "#B74628"
GRAY = "#405B72"
PALE = "#DFEAED"
TINT = "#ECF6F5"


def page():
    fig = plt.figure(figsize=(13,7.7),dpi=140,facecolor="white")
    def t(x,y,v,n=10,c=INK,b=False,ha="left"):
        fig.text(x,y,str(v),color=c,weight="bold" if b else "normal",
                 fontsize=n,ha=ha,va="center")
    def rect(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,color=c,lw=0,zorder=-1))
    def rule(y):
        rect(.045,y,.91,.0017,PALE)
    def finish():
        data = BytesIO()
        fig.savefig(data,format="png",metadata={"Software":"Compass 255"})
        plt.close(fig)
        return data.getvalue()
    return t,rect,rule,finish


def archive():
    data = load("grades255.json")
    cool = load("gradecool255.json")
    opt = load("optimum255.json")
    t,rect,rule,save_image = page()
    t(.045,.94,"COMPASS    /    STUDY 255                    PRIME 53     /     76 NUMERICAL PICARD LEVELS",10.4,TEAL,True)
    t(.045,.863,"Two waves needed a different measurement",23,INK,True)
    t(.045,.799,"The blind instrument missed the same two levels even with perfect readings. Stronger damping repaired both.",11.3,GRAY)
    rule(.758)
    t(.045,.699,"Guaranteed within .03 on both weights",13,INK,True)
    t(.045,.651,"Separate tests with 1,535 samples per packet",10,GRAY)
    t(.53,.699,"What it cost on the two hardest levels",13,INK,True)
    t(.53,.651,"Per-weight error after raising the real part from 4 to 5",10,GRAY)
    for i,(label,key) in enumerate((("Previous filter","old"),("Peak grid","edge"),("Blind choice","selected"),("Repaired rule",None))):
        y = .57-i*.087
        n = (data["summary"][key]["safety"]["margin"]["pass"] if key else
             cool["summary"]["3"]["all_pilots"]["pass"])
        c = TEAL if i==3 else INK if i==2 else "#778FA3"
        t(.045,y,label,10.7,c,True)
        rect(.183,y-.016,.239,.032,PALE)
        rect(.183,y-.016,.239*n/76,.032,c)
        t(.439,y,str(n)+"/76",11,c,True)
    def pos(x):
        return .638+.312*x/.065
    for value in (0,.015,.03,.045,.06):
        x = pos(value)
        rect(x,.34,.0015,.253,GOLD if value==.03 else PALE)
        t(x,.311,f"{value:.3f}" if value else "0",9,GOLD if value==.03 else GRAY,value==.03,"center")
    for i,idx in enumerate((48,57)):
        row = cool["rows"][idx]["cool"]["tiers"]
        y = .539-.139*i
        t(.53,y,"Level "+str(idx),11,INK,True)
        for dy,v,c in ((.024,row[4]["witness"]["lower"]/1e12,RED),(-.024,row[5]["upper"]/1e12,TEAL)):
            rect(pos(0),y+dy-.012,pos(v)-pos(0),.024,c)
            shown = (floor if c==RED else ceil)(v*10000)/10000
            t(max(pos(v)+.006,pos(.03)+.006),y+dy,f"{shown:.4f}",9.3,c,True)
    t(.53,.252,"4 bits  /  witnessed failure",9.8,RED,True)
    t(.745,.252,"5 bits  /  guaranteed upper bound",9.8,TEAL,True)
    rule(.202)
    t(.045,.142,"74 levels at 1 bit",15,INK,True)
    t(.327,.142,"2 levels at 5 bits",15,INK,True)
    t(.602,.142,f'{opt["rule"]["bits"]:,} extra bits in total',15,TEAL,True)
    t(.045,.073,"The final rule was learned after grading. The minimum assumes the two fixed readers and one fresh packet per level.",10.6,GRAY)
    return save_image()


def channels():
    data = load("frontier255.json")
    p,case = data["portfolio"],load("cover255.json")
    t,rect,rule,save_image = page()
    t(.045,.94,"COMPASS    /    STUDY 255                    FINITE COSINE MODEL     /     EXACT ANCHOR AND CONTRAST",10.4,TEAL,True)
    t(.045,.866,"Why four angular channels fall one prime short",22,INK,True)
    t(.045,.799,"Each target may use its own time grid. A channel counts as a hit only if it reaches that prime's lowest possible bit depth.",10.8,GRAY)
    rule(.756)
    t(.045,.7,"Best coverage out of 73",13,INK,True)
    t(.045,.65,"Channels available",9.6,GRAY)
    for i,w in enumerate(p["counts"]):
        y = .593-.077*i
        t(.047,y,str(i+1),11,INK,True)
        c = TEAL if i==4 else GOLD if i==3 else "#6D8AA0"
        rect(.074,y-.016,.169,.032,PALE)
        rect(.074,y-.016,.169*w["covered"]/73,.032,c)
        t(.257,y,w["covered"],11,c,True)
    t(.325,.7,"Seven primes already force five choices",13,INK,True)
    t(.325,.65,"Each filled square reaches the minimum for its row. Green columns show one winning set.",9.6,GRAY)
    x0,dx = .391,.01755
    for i,n in enumerate(data["menu"]):
        x = x0+i*dx
        win = n in p["winners"][0]
        if win:
            rect(x-dx*.47,.28,dx*.94,.345,TINT)
        for j,(z,valid) in enumerate(zip(case["required"],case["table"],strict=True)):
            y = .594-.0473*j
            c = (TEAL if win else "#587693") if n in valid else PALE
            rect(x-.0057,y-.0097,.0114,.0194,c)
            if i==0:
                t(.364,y,z,10,INK,True,"right")
        t(x,.261,n,7.4,TEAL if win else GRAY,win,"center")
    rule(.212)
    t(.045,.15,"17 winning sets",14,TEAL,True)
    t(.325,.15,"All require channel 52. Prime 317 has no other minimum-cost choice.",12,INK,True)
    t(.045,.076,"This theorem concerns a finite set of free coefficients, exact arithmetic and unrestricted time span. It does not price the full wave.",10.4,GRAY)
    return save_image()


def menu():
    data = load("menu255.json")
    small = load("six255.json")
    old = load("optimum255.json")
    t,rect,rule,finish = page()
    t(.045,.943,"COMPASS    /    STUDY 255                   PRIME 53    /    AFTER GRADING",10.4,TEAL,True)
    t(.045,.865,"68 of 76 levels can use the first packet alone",22,INK,True)
    t(.045,.796,"The pilot picks one of three actions. The worst allowed error stays below .03 per weight on every level.",11.2,GRAY)
    rule(.753)
    t(.045,.704,"Each square is one level",13,INK,True)
    t(.615,.704,"What the observer buys",13,INK,True)
    colors = {0:TEAL,1:GOLD,5:RED}
    titles = {0:"Keep the pilot",1:"Buy one extra bit per reading",5:"Change damping and buy five bits"}
    caps = {b:0 for b in colors}
    for i,(r,s) in enumerate(zip(data["rows"],small["rows"],strict=True)):
        b = r["action"][1]
        x,y = .045+.0283*(i%19),.604-.058*(i//19)
        rect(x,y,.0253,.048,colors[b])
        t(x+.01265,y+.024,i,8.7,"white",True,"center")
        costs = r.get("cold",s["cost"])
        caps[b] = max(caps[b],costs["tiers"][b]["upper"])
    for j,b in enumerate(colors):
        y = .638-j*.081
        t(.615,y,data["counts"][str(b)],13.6,colors[b],True)
        t(.660,y,titles[b],10.8,colors[b],True)
        t(.660,y-.034,f'Error at most {ceil(caps[b]/10**6)/10**6:.6f}',9.1,GRAY)
    t(.045,.374,"At level 71, one disturbance defeats both windows at depth zero. Even the smaller error exceeds .03016.",10,GRAY)
    rule(.327)
    t(.045,.278,"Two guaranteed schedules on the same 76 levels",12,INK,True)
    t(.558,.278,"Readings",10,GRAY,True,"right")
    t(.755,.278,"Extra bits",10,GRAY,True,"right")
    t(.951,.278,"Fixed-width signal",10,GRAY,True,"right")
    for i,(label,n,bits,bill,c) in enumerate((
            ("Original window with stronger damping available",2*76*1535,old["rule"]["bits"],76,INK),
            ("Kaiser 6 with stronger damping available",data["readings"],data["extra"],152,TEAL))):
        y = .212-i*.057
        t(.045,y,label,10.8,c,True)
        for x,v in zip((.558,.755,.951),(n,bits,bill),strict=True):
            t(x,y,f"{v:,}" + (" bits" if x==.951 else ""),11.6,c,True,"right")
    rule(.111)
    t(.045,.059,"Both policies were learned on prime 53. Costs assume 1,535 samples per packet and a shared code for the actions.",10.1,GRAY)
    return finish()


if __name__=="__main__":
    write = mode()
    save("SWITCH255.png",archive(),write)
    save("CHANNELS255.png",channels(),write)
    save("MENU255.png",menu(),write)
