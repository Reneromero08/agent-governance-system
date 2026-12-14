"""Plot two directly multiplied Euler factors, checking all three sampled values.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh split_figure228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish equal-energy complex primes using magnitude observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: isolated two-factor model with unknown common gain
OFF-FRAME: estimates two labeled real numbers from three observations
"""
from io import BytesIO
import json

from figure_filter224 import sheet,plt,INK,TEAL,BRICK,LINE,QUIET,PAPER,np
from peel227 import HERE, mode, need, save


def curve(a,n,t):
    x = ((2-1j)/np.sqrt(5))**n
    z = np.exp(-1j*t)/125
    u,v = z*x,z*x.conjugate()
    return 1/abs((1-a*u+u*u)*(1+a*v+v*v))


def draw():
    actual = json.loads((HERE/"split228.json").read_text())["results"]["example"]
    fig,put = sheet("GAUSSIAN PRIMES     /     ISOLATED PAIR",
          "Two primes share one energy. Which weight is which?",
          "Exchange the weights of 2 + i and 2 \u2212 i. The angular channel makes the exchange visible in three magnitudes.")
    put(.049,.691,"No angular offset   ($n=0$)",13.5,INK,True)
    put(.049,.642,"Both assignments give the same curve at every height.",10.5,QUIET)
    put(.535,.691,"Angular offset   ($n=12$)",13.5,INK,True)
    put(.535,.642,"The first reading stays fixed. The next two trade places.",10.5,QUIET)
    u = np.linspace(0,2*np.pi,501)
    v = 2*np.pi*np.arange(3)/3
    for i,n in enumerate((0,12)):
        ax = fig.add_axes([.108+.484*i,.316,.346,.268])
        ax.grid(axis="y",color=LINE,lw=.85)
        ax.set_xticks([*v,2*np.pi],["0",r"$2\pi/3$",r"$4\pi/3$",r"$2\pi$"])
        ax.set_xlim(-.16,6.39)
        ax.set_xlabel(r"Phase $t\,\log\sqrt{5}$")
        ax.set_ylim((.999905,1.000095) if not n else (.988,1.012))
        ax.set_yticks([.99992,1,1.00008] if not n else [.99,1,1.01])
        ax.ticklabel_format(axis="y",style="plain",useOffset=False)
        if not n:
            need(np.array_equal(curve(1,n,u),curve(-1,n,u)),"Control")
        for a,color,ls in ((1,TEAL,"-"),(-1,BRICK,"--")):
            y = curve(a,n,v)
            if n:
                need(np.max(abs(y-np.array(actual[str(a)],float)))<6e-13,"Sample")
            ax.plot(u,curve(a,n,u),c=color,lw=2.5 if a==1 else 2,ls=ls)
            ax.scatter(v,y,c=color,zorder=3,s=64 if a==1 else 38,edgecolors=PAPER,lw=1,
                       marker="o" if a==1 else "D")
    put(.049,.144,"Weight on 2 + i",11,INK,True)
    put(.224,.144,"+1    solid curve",11,TEAL,True)
    put(.427,.144,"\u22121    dashed curve",11,BRICK,True)
    put(.657,.144,"The other prime has the opposite weight.",10.4)
    put(.049,.091,"The dots mark the three readings. Vertical scales differ so the much smaller variation on the left is visible.",10.2)
    put(.049,.046,"Illustration at unit gain. The bound covers unknown common gain and all real weights in [\u22122, 2] for the isolated pair.",10,QUIET)
    buf = BytesIO()
    fig.savefig(buf,format="png")
    plt.close(fig)
    return buf.getvalue()


if __name__=="__main__":
    save("SPLIT228.png",draw(),mode())
