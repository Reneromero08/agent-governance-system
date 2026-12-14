"""Draw the zero-return ambiguity, the distinguishing probes and every lattice comparison.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes
"""

from io import BytesIO
import json
from math import pi
from figure_filter224 import sheet,plt,INK,TEAL,BRICK,LINE,QUIET,BLUE,PAPER,np
from peel227 import HERE,mode,need,save


def finish(fig):
    b = BytesIO()
    fig.savefig(b,format="png")
    plt.close(fig)
    return b.getvalue()


def data(k):
    return json.loads((HERE/(k+"229.json")).read_bytes())


def returns():
    fig,put = sheet("ANGULAR INDEX     /     n = 12",
                    "A hidden prime can leave a perfect zero",
                    "Each return cancels the gain and both target primes. What remains depends on the extra factor and its weight.")
    put(.049,.692,"One return can miss 1 + i",13.6,INK,True)
    put(.049,.643,"Change in log magnitude, in thousandths",10.6,QUIET)
    put(.542,.692,"Two returns reveal a direction",13.6,INK,True)
    put(.542,.643,"Possible residuals from one additional prime",10.6,QUIET)
    a = fig.add_axes([.10,.328,.346,.268])
    b = fig.add_axes([.60,.328,.339,.268])
    for ax in (a,b):
        ax.grid(color=LINE,lw=.7)
        ax.axhline(0,color=QUIET,lw=1.0)
        ax.set_axisbelow(True)
    def h(p,k,d):
        v = np.exp(-12j*np.angle(p)-(6+2j*pi*k/np.log(np.sqrt(5)))*np.log(abs(p)))
        return -np.log(abs(1-d*v+v*v))
    def delta(p,k,d):
        return 1000*(h(p,k,d)-h(p,0,d))
    d = np.linspace(-.125,.075,300)
    x = data("symmetric")["optional"]["null_weight"][0]/1e18
    need(abs(delta(1+1j,1,x))<1e-10,"Return")
    a.axvline(x,c=QUIET,lw=1,ls=":")
    for k,col in ((1,BRICK),(2,TEAL)):
        a.plot(d,delta(1+1j,k,d),c=col,lw=2.4,label="First return" if k==1 else "Second return")
        y = delta(1+1j,k,x)
        a.scatter(x,y,s=64,c=col,zorder=3,edgecolors=PAPER)
        a.annotate("0.00" if k==1 else f"{y:.2f}",(x,y),xytext=(9,-10 if k==1 else 9),
                   textcoords="offset points",fontsize=10.2,weight="bold",color=col)
    a.set_xlim(-.125,.075)
    a.set_xticks([-.10,-.05,0,.05])
    a.set_ylim(-29,29)
    a.set_xlabel("Weight on 1 + i")
    a.legend(loc="lower right",frameon=True,facecolor=PAPER,framealpha=.95,edgecolor="none",fontsize=9)
    b.axvline(0,c=QUIET,lw=1)
    b.set_xlim(-1.48,1.48)
    b.set_ylim(-1.07,1.07)
    b.set_xticks([-1,-.5,0,.5,1])
    b.set_yticks([-1,-.5,0,.5,1])
    b.set_ylabel("Return 9  ($\\times 10^{-3}$)")
    b.set_xlabel("Return 1  ($\\times 10^{-3}$)")
    for p,c,w,label in ((3,BLUE,-.48,"3"),(3+2j,TEAL,-1.08,"3 + 2i"),(3-2j,BRICK,-1.45,"3 \u2212 2i")):
        d = np.linspace(-2,2,201)
        b.plot(delta(p,1,d),delta(p,9,d),c=c,lw=2.5)
        x,y = delta(p,1,w),delta(p,9,w)
        b.text(x,y,label,color=c,weight="bold",fontsize=10.3,ha="center",va="center",
               bbox=dict(fc=PAPER,ec="none",pad=1.4))
    b.scatter(0,0,c=INK,s=35,zorder=4,edgecolors=PAPER)
    put(.049,.145,"Near weight \u22120.022984 the first return vanishes. The second still exposes 1 + i.",12.7,TEAL,True)
    put(.049,.091,"On the right, different weights move along different curves. Near the origin, 10 ppm noise can hide which prime produced the signal.",10.1)
    put(.049,.046,"One extra factor at a time. Curves show clean signals. The right panel zooms in around zero and clips the outer branches.",9.9,QUIET)
    return finish(fig)


def transfer():
    d = data("grade")
    p = data("forecast")
    fig,put = sheet("GAUSSIAN LATTICE     /     48 PRODUCTS",
          "Eight readings recovered all 144 target weights",
          "Each point shows the largest of three weight errors for one product. Extra readings account for other primes in the same spectrum.")
    ax = fig.add_axes([.112,.331,.79,.365])
    ax.set_yscale("log")
    ax.set_ylim(.0001,1.1)
    ax.set_xlim(.2,49)
    ax.set_yticks([.0001,.001,.01,.1,1],[".0001",".001",".01",".1","1"])
    ax.set_xticks([1,8,16,24,32,40,48])
    ax.minorticks_off()
    ax.set_ylabel("Worst absolute error")
    ax.set_xlabel("Product in the held-out panel")
    ax.grid(axis="y",color=LINE,lw=.65)
    ax.axhline(.03,c=INK,ls="--",lw=1.1)
    ax.text(49.25,.03,".03",fontsize=10,va="center",color=INK,weight="bold")
    x = np.arange(1,49)
    for a,c,m,caption in (("return",BRICK,"x","Four readings"),("eight",TEAL,"o","Eight readings")):
        v = np.array([list(map(float,f[a])) for f in p["rows"]])
        y = abs(v-np.array(d["centers"])/10**15).max(axis=1)
        need(abs(max(y)-d["results"][a]["peak"]/10**15)<2e-15 and min(y)>.0001,"Plot limits")
        ax.scatter(x,y,c=c,s=31,marker=m,label=caption,zorder=3)
    ax.legend(frameon=False,ncol=2,loc="lower center",fontsize=10.5)
    put(.049,.145,"Four readings missed 90 of 144 weights. Eight also passed both 9.5 ppm stress tests.",12.4,TEAL,True)
    put(.049,.091,"The eight-reading peak was .01313 on clean data and .01517 under targeted noise. The analytic 10 ppm bound is .02782.",10.3)
    put(.049,.046,"The panel uses products of two Gaussian Hecke character L-functions. The test assumes a shared unknown gain and bounded real local weights.",9.75,QUIET)
    return finish(fig)


if __name__=="__main__":
    write = mode()
    for key,maker in (("RETURN229.png",returns),("ANGULAR229.png",transfer)):
        save(key,maker(),write)
