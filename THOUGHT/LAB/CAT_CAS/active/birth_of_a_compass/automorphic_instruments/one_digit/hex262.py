"""Draw the selected strips and the two costs of the midpoint calculation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh hex262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from itertools import combinations
import numpy as np
from plot262 import layout,axis,INK,TEAL,GRAY,PALE
from grade254 import load
from peel227 import mode,save,need


def polygon(widths):
    lines = [(np.array([np.cos(t),np.sin(t)]),s*d/1e6)
             for t,d in zip(np.arange(8)*np.pi/8,widths[:8],strict=True) if d
             for s in (1,-1)]
    vertices = []
    for (u,a),(v,b) in combinations(lines,2):
        if abs(u@v)>.9999999:
            continue
        x = np.linalg.solve([u,v],[a,b])
        if all(abs(w@x)<=abs(h)+1e-8 for w,h in lines):
            vertices.append(x)
    return np.array(sorted(vertices,key=lambda p:np.arctan2(p[1],p[0])))


def figure():
    cut = load("cut262.json")
    message = load("wire262.json")
    fan = load("fan262.json")
    chart = load("support262.json")
    outline = polygon(message["widths"])
    all_axes = polygon(fan["dual"]["axes"])
    need(len(outline)==6 and len(all_axes)==16,"Shape")
    n = message["bill"]["count"]
    need(n==384 and cut["summary"]["sites"]==n and chart["optimal"]==603,"Costs")
    f,t,bar,finish = layout("OBSERVATION COST    /    FIXED GAIN",
        "Three directions were enough to bound the midpoint",
        "The Compass kept three of eight directions in the complex plane, plus two amplitude checks. Together they use 384 distinct sensor times.")
    t(.042,.746,"Allowed first-order motion",14,INK,True)
    t(.042,.701,"Three directions",10,TEAL,True)
    t(.181,.701,"All eight",10,INK,True)
    t(.282,.701,"Units of 0.000001",9,GRAY)
    a = axis(f,[.084,.255,.335,.408])
    a.set_xlim(-35,35)
    a.set_ylim(-28,28)
    a.set_aspect("equal",adjustable="box")
    a.set_yticks([-20,-10,0,10,20])
    a.set_xticks([-30,-20,-10,0,10,20,30])
    a.set_xlabel("Real displacement",color=GRAY,labelpad=7)
    a.set_ylabel("Imaginary displacement",color=GRAY,labelpad=5)
    a.fill(*outline.T,facecolor="#CAEAE3",edgecolor=TEAL,lw=2.0,zorder=2)
    core = np.vstack([all_axes,all_axes[0]])
    a.plot(*core.T,color=INK,lw=1.5,ls="--",zorder=3)
    for k in cut["summary"]["axes"][:3]:
        u = np.array([np.cos(k*np.pi/8),np.sin(k*np.pi/8)])
        a.annotate("",xy=u*message["widths"][k]*.78e-6,xytext=(0,0),
                   arrowprops=dict(arrowstyle="-|>",color=TEAL,lw=1.3))
    a.scatter(*outline.T,s=25,color=TEAL,zorder=5)
    a.scatter([0],[0],marker="+",color=INK,s=60,zorder=5)
    t(.485,.746,"How many readings does the task require?",14,INK,True)
    rows = [("Original measurement grid",10240,GRAY),
            ("Exact optimum for ten linear estimates",603,INK),
            ("Same midpoint target, smaller proof",n,TEAL)]
    for j,(label,v,color) in enumerate(rows):
        y = .674-j*.095
        t(.485,y,label,11,color,True)
        t(.942,y,format(v,","),13,color,True,"right")
        bar(.485,y-.043,.457,.014,PALE)
        bar(.485,y-.043,.457*v/10240,.014,color)
    t(.485,.392,"Largest possible separation of two midpoints",12,INK,True)
    lo = message["witness"]/1e6
    hi = message["certificate"]["upper"]/1e6
    t(.485,.327,f"{lo:.3f}   to   {hi:.3f}",19,TEAL,True)
    t(.485,.271,"Millionths of one unit, including the nonlinear error.",10,GRAY)
    t(.485,.221,"The 7,521-byte message includes the schedule and proof.",10,GRAY)
    t(.057,.111,"The smaller proof keeps 3.75% of the time samples. Its error guarantee holds for this particular set of readings.",11.5,INK,True)
    t(.042,.031,"Constructed finite waves with 139 adjustable prime pairs. The schedule was selected after the full experiment. The minimum cost for the nonlinear task is open.",9,GRAY)
    return finish()


if __name__=="__main__":
    save("HEX262.png",figure(),mode())
