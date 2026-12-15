"""Explain the last refusal and independently enclose the six displayed locations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
"""

from io import BytesIO
from itertools import combinations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from flint import ctx
from plot259 import axis,INK,TEAL,RED,GRAY,PALE,TINT,GOLD
from contour260 import X0,Y0,A,B,H,K,Q,series,proposals
from grade260 import census,reference
from truth260 import path
from grade254 import load
from peel227 import mode,save,need,digest

INDEX = 55


def case():
    result = load("grade260.json")["rows"][INDEX]
    need(result["id"]==12 and result["estimates"]==[None,None,6],"Explanatory case")
    p = series([load("posterior260.json")["rows"][INDEX]])[0]
    roots,_ = proposals(p)
    need(len(roots)==6 and all((x-a)**2+(y-b)**2>400**2
         for (x,y),(a,b) in combinations(roots,2)),"Distinct proposals")
    data = path().read_bytes()
    need(digest(data)==load("truth260.json")["archive"],"Reference")
    ctx.prec,ctx.threads = 224,1
    truth = reference(np.frombuffer(data,dtype="<f8").reshape(76,-1)[[INDEX]])[0]
    for xy in roots:
        need(census(truth,dict(center=xy,radius=200))["count"]==1,"Illustration disk")
    c = np.array([complex(z) for z in p.coeffs()])
    def absolute(x,y):
        w = (x-float(X0))+1j*(y-float(Y0))
        return abs(np.polynomial.polynomial.polyval(w,c))
    unit = load("tight260.json")["unit"]
    r = load("tight260.json")["rows"][INDEX]["radius"]/unit
    return absolute,np.array(roots)/Q,r


def page():
    f,z,r = case()
    fig = plt.figure(figsize=(13.9,8.6),dpi=145,facecolor="white")
    def label(x,y,s,size=10,color=INK,bold=False,ha="left"):
        fig.text(x,y,s,color=color,weight="bold" if bold else "normal",
                 va="center",fontsize=size,ha=ha)
    def tile(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,color=c,lw=0,zorder=-1))
    label(.047,.95,"COMPASS     /     STUDY 260                                     FINITE PICARD WAVES",10,TEAL,True)
    label(.047,.889,"Counting zeros from magnitude alone",26,INK,True)
    label(.047,.834,"The Compass measured log magnitudes at real part 7. Every zero below lies off that line. No phase reading was supplied.",11,GRAY)
    tile(.047,.801,.907,.0017,PALE)
    label(.047,.762,"Where the last case became decidable",14,INK,True)
    label(.047,.722,"Level 12    /    packet 55    /    six zeros in the rectangle",10,GRAY)
    ax = fig.add_axes([.088,.254,.283,.422])
    x = np.linspace(float(A),float(B),340)
    y = np.linspace(float(H),float(K),440)
    m = f(x[None,:],y[:,None])
    cmap = LinearSegmentedColormap.from_list("field",["#FFDB96","#2EAFAD","#147081","#143E58","#0C2236"])
    ax.imshow(np.log10(m+.00001),origin="lower",aspect="auto",cmap=cmap,
              extent=[x[0],x[-1],y[0],y[-1]],vmin=-1.75,vmax=.52)
    ax.contour(x,y,m,levels=[.2,.5,.8,1.,1.35,1.85,2.5],colors="white",alpha=.24,linewidths=.65)
    ax.set_xlim(.5,6)
    ax.set_ylim(float(H),float(K))
    ax.set_xlabel("Real part  \u03c3",color=GRAY,labelpad=6)
    ax.set_ylabel("Imaginary part  t",color=GRAY,labelpad=5)
    ax.tick_params(labelsize=9,colors=GRAY,length=0,pad=6)
    ax.set_xticks([.5,2,3,4,5,6])
    ax.set_yticks([2,4,6,8,10,12])
    ax.scatter(*z.T,s=44,ec=INK,fc="white",lw=1.1,zorder=4,clip_on=False)
    top = z[z[:,1].argmax()]
    ax.scatter(*top,s=85,ec=INK,fc="#FFD999",lw=1.2,zorder=5,clip_on=False)
    ax.annotate("Near the top edge",xy=top,xytext=(2.08,11.72),color="white",
                fontsize=10,weight="bold",arrowprops=dict(arrowstyle="-",lw=1,color="white"))
    label(.455,.762,"A closer look along the top edge",14,INK,True)
    label(.455,.722,"The estimated wave clears the local error bound by a narrow margin.",10,GRAY)
    q = axis(fig,[.505,.473,.43,.195])
    xx = np.linspace(1.1315,1.1435,481)
    yy = 1000*f(xx,float(K))
    q.plot(xx,yy,color=INK,lw=2.7)
    q.axhline(1000*r,color=RED,ls="--",lw=1.7)
    q.plot(xx,1000*r*2**(-.5*(xx-.5)),color=TEAL,lw=2)
    k = yy.argmin()
    q.scatter(xx[k],yy[k],s=52,color=INK,edgecolor="white",zorder=5)
    q.set_xlim(xx[0],xx[-1])
    q.set_ylim(4.6,9.25)
    q.set_xticks([1.132,1.135,1.138,1.141,1.143])
    q.set_ylabel("Magnitude  \u00d7 1,000",color=GRAY,fontsize=9)
    q.text(1.132,6.64,"Uniform bound",fontsize=9,color=RED,weight="bold")
    q.text(1.132,4.81,"Local bound",fontsize=9,color=TEAL,weight="bold")
    q.text(xx[k],yy[k]+.35,"5.77",ha="center",fontsize=9,color=INK,weight="bold")
    label(.72,.415,"Real part  \u03c3   at   t = 12.615",9,GRAY,False,"center")
    label(.455,.36,"76 packets, 10,240 readings each",12,INK,True)
    for i,(n,s) in enumerate(zip((73,75,76),("First bound","Shared error, refined","Local real part"))):
        h = .319-i*.04
        label(.455,h,s,10,GRAY)
        for j in range(76):
            tile(.616+.00382*j,h-.008,.0032,.016,TEAL if j<n else "#EBC6BC")
        label(.951,h,str(n),11,INK,True,"right")
    label(.455,.203,"Counts issued before grading. All issued counts agreed.",9,GRAY)
    tile(.047,.067,.907,.091,TINT)
    label(.065,.128,"417 zeros in 76 rectangles",12,TEAL,True)
    label(.065,.095,"Independent grading covered every boundary.",9,INK)
    label(.44,.128,"A single tape can still fit two waves with 5 and 6 zeros",12,INK,True)
    label(.44,.095,"An analytic pair places one zero on opposite sides of the very same rectangle.",9,GRAY)
    label(.047,.032,"Dots show six separately checked locations after grading. Lighter shading means smaller estimated magnitude. Finite sums only.",9,GRAY)
    data = BytesIO()
    fig.savefig(data,format="png",metadata={"Software":"Compass 260"})
    plt.close(fig)
    return data.getvalue()


if __name__=="__main__":
    write = mode()
    save("CONTOUR260.png",page(),write)
