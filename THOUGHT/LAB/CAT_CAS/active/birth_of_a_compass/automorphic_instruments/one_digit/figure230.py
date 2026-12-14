"""Plot the numerical G wave and compare the range and errors of five frozen designs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure230.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention
"""


import json

from figure_filter224 import sheet,plt,INK,TEAL,BRICK,LINE,QUIET,BLUE,PAPER,np,AMBER
from figure229 import finish
from matplotlib.colors import LinearSegmentedColormap
from peel227 import HERE,mode,need,save
from picard230 import solve


def data(k):
    return json.loads((HERE/(k+"230.json")).read_bytes())


def wave():
    grade = data("grade")
    rows = grade["rows"]
    seed = rows[3]["seed"]
    w,e = solve(seed)
    need(seed=="25.72392169" and max(e)<1e-8,"Mode")
    h = 1.
    x = np.linspace(0,.5,361)
    S = np.sin(np.outer(x,np.arange(w.m+1)*2*np.pi))
    coeff = 4*h*w.k(w.freq*h)*w.coef
    base = (S[:,w.v]*coeff)@S[:,w.u].T
    img = base-base.T
    need(abs(img).max()>0,"Wave amplitude")
    img /= abs(img).max()
    fig,put = sheet("PICARD     /     SIX HELD-OUT MODES",
                    "Which wave lets us recover the prime weights?",
                    "The same decoder reads eight magnitudes. The even companion supplies a separate check on each prediction.")
    put(.049,.697,"The odd wave at 25.72392169",13.3,INK,True)
    put(.049,.648,"Reflection across the diagonal reverses the sign.",10.4,QUIET)
    a = fig.add_axes([.061,.235,.222,.375])
    cm = LinearSegmentedColormap.from_list("wave",[BRICK,"#DC8665",PAPER,"#4AA7A3",TEAL])
    a.imshow(img,extent=(0,.5,0,.5),origin="lower",vmin=-1,vmax=1,cmap=cm)
    a.plot([0,.5],[0,.5],color=INK,ls=(0,(3,4)),lw=.85)
    a.set(xticks=[],yticks=[])
    for y,c,name in ((.555,TEAL,"Positive"),(.50,BRICK,"Negative"),(.445,QUIET,"Zero line")):
        put(.299,y,name,10.6,c,True)
    put(.299,.338,"Height  1",9.9,QUIET)
    put(.299,.289,"0 to \u00bd on",9.6,QUIET)
    put(.299,.255,"both axes",9.6,QUIET)
    put(.439,.697,"Worst error on each three-weight prediction",13.3,INK,True)
    put(.439,.648,"Eight on a lift",10.4,TEAL,True)
    put(.58,.648,"Original four on a lift",10.4,BLUE,True)
    put(.783,.648,"Eight on raw odd",10.4,BRICK,True)
    b = fig.add_axes([.527,.277,.421,.319])
    b.set_xscale("log")
    b.set(xlim=(.002,6),ylim=(5.55,-.55),yticks=np.arange(6),
          yticklabels=[format(float(r["seed"]),".4f") for r in rows])
    b.set_xticks([.003,.01,.03,.1,.3,1,3],[".003",".01",".03",".1",".3","1","3"])
    b.minorticks_off()
    b.grid(axis="y",color=LINE,lw=.85)
    b.axvspan(.002,.03,color="#E6F0ED")
    b.axvline(.03,ls="--",c=QUIET,lw=1)
    b.set_axisbelow(True)
    for k,c,m in (("eight",TEAL,"o"),("return",BLUE,"s"),("raw_odd",BRICK,"X")):
        v = [max(s[1] for s in row["score"][k])/grade["scale"] for row in rows]
        need(.002<min(v) and max(v)<6,"Plot scale")
        b.scatter(v,np.arange(6),c=c,s=55,marker=m,zorder=3)
    put(.049,.145,"All 18 weights passed on the Hecke lift. The raw odd input missed all 18 with this decoder.",12.1,TEAL,True)
    put(.049,.09,"The shaded region ends at .03. The original four readings passed 8 of 18. The two branches exchange under conjugation.",10.2)
    put(.049,.046,"Numerical Picard wave, normalized amplitude. Each grade assumes the printed spectral parameter within 0.0000001 and bounded real weights.",9.65,QUIET)
    return finish(fig)


def clocks():
    designs = data("clocks")["designs"]
    results = data("measure")["panels"]
    keys = ["four","five","six","neon","eight"]
    y = np.arange(5)
    peak = np.array([max(designs[k]["ceiling"]) for k in keys])/1e12
    heights = np.array([max(designs[k]["heights"]) for k in keys])/1e12
    def panel(names):
        return np.array([max(results[n][key][a]["peak"][0] for a in ("clean","plus","minus")
                             for n in names) for key in keys])/1e12
    fresh = panel(["fresh"])
    both = panel(["primary","conjugate"])
    need(np.all((fresh<peak)&(both<peak)&(peak<.03)),"Wrong comparison")
    fig,put = sheet("GAUSSIAN PRIMES     /     10 PPM",
                    "Four readings work if we can reach far enough",
                    "Five schedules recover the same three weights. Seven gives the tightest bound. Six needs the shortest range.")
    put(.049,.694,"Highest sample position",13.6,INK,True)
    put(.049,.644,"Imaginary height t, on a logarithmic scale",10.5,QUIET)
    put(.483,.694,"Worst absolute error",13.6,INK,True)
    for x,c,s in ((.483,BLUE,"Picard lifts"),(.609,TEAL,"48 new products"),(.779,BRICK,"Model bound")):
        put(x,.644,s,10.3,c,True)
    a = fig.add_axes([.14,.277,.287,.318])
    b = fig.add_axes([.49,.277,.452,.318])
    a.set_xscale("log")
    a.set(xlim=(50,6400),yticks=y,yticklabels=["4 reads","5 reads","6 reads","7 \u00b7 Neon","8 reads"])
    a.set_xticks([50,100,300,1000,3000],["50","100","300","1,000","3,000"])
    a.minorticks_off()
    b.set(xlim=(0,.0307),yticks=y,yticklabels=[])
    b.set_xticks([0,.005,.01,.015,.02,.025,.03],["0",".005",".01",".015",".02",".025",".03"])
    for ax in (a,b):
        ax.set_ylim(4.6,-.6)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=LINE,lw=.8)
    a.hlines(y,50,heights,color=INK,lw=2)
    a.scatter(heights,y,color=INK,s=39,zorder=3)
    for i,h in enumerate(heights):
        a.text(h*1.17,i,f"{h:,.1f}",va="center",size=10.4,weight="bold")
    b.axvline(.03,ls="--",color=QUIET,lw=1)
    b.hlines(y,both,peak,color="#AFBEBC",lw=1.6)
    for x,c,m in ((both,BLUE,"s"),(fresh,TEAL,"o"),(peak,BRICK,"D")):
        b.scatter(x,y,c=c,s=50,marker=m,zorder=3)
    put(.049,.145,"Four readings reach 32 times farther than the original eight. Every schedule stayed below .03.",12.1,TEAL,True)
    put(.049,.091,"Peaks include clean readings and both 9.5 ppm disturbances. The two lifts of each of six Picard modes share one spectral seed.",10.2)
    put(.049,.046,"The bound assumes a common unknown gain, real local weights between -2 and 2, angular index 12, real part 6 and exact sampling positions.",9.7,QUIET)
    return finish(fig)


if __name__=="__main__":
    write = mode()
    for key,maker in (("PICARD230.png",wave),("CLOCKS230.png",clocks)):
        save(key,maker(),write)
