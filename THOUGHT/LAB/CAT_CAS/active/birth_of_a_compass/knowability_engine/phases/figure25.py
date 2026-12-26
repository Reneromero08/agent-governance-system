"""Two distinct sources of abstention on the sealed E25 forecasts.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from io import BytesIO
from math import ceil
import sys
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from units25 import S,EPS,HERE,read,need

a,b=read("scores")["panels"]
alpha,beta=read("inferred")["panels"]
ink="#152f49"
slate="#475f75"
teal="#047569"
ochre="#f5be5c"
violet="#654891"
soft="#eaf1f6"
fig=plt.figure(figsize=(14,8.8),facecolor="#ffffff")


def label(x,y,t,size=11,c=ink,bold=False,align="left"):
    fig.text(x,y,t,fontsize=size,color=c,fontweight="bold" if bold else "normal",
             va="center",ha=align)


def box(x,y,w,h,c):
    fig.add_artist(Rectangle((x,y),w,h,fc=c,ec="none",transform=fig.transFigure,zorder=-1))


label(.055,.949,"PRIMON    /    THE GEOMETRY OF KNOWABILITY                                      E25     \u2022     COMPLEX WAVES",10,teal,True)
label(.055,.886,"Knowing every phase still leaves two ways to lose an answer",21,ink,True)
label(.055,.832,"Each panel hides 16 modes. The reader saw 24 complex heights, 16 calibration mixtures and 28 new waves. It saw no prime readings.",11.5,slate)
label(.055,.752,"01    Which modes fit?",14,ink,True)
label(.461,.752,"02    Which new prime answers could we certify?",14,ink,True)
for i,(c,t) in enumerate([(teal,"Certified"),(ochre,"Error bound too wide"),(violet,"Lost in block totals")]):
    x=[.461,.574,.766][i]
    box(x,.686,.014,.021,c)
    label(x+.02,.696,t,10,slate)
label(.055,.696,"Each cell is one mode. A shared color in",10,slate)
label(.055,.669,"the outlined blocks means a shared phase.",10,slate)
for i,(z,r,name) in enumerate([(alpha,a,"A    Quadratic"),(beta,b,"B    Mixed")]):
    y=.583-.147*i
    label(.055,y+.028,name,11,ink,True)
    label(.241,y+.028,f'{len(z["groups"])} phases',11,teal,True)
    u=.055
    dx=.0206
    for g in z["groups"]:
        m=z["main"]["survivors"][g]
        c={"C47":"#c65b2e","C71":violet}.get(g,slate)
        if m>1:
            box(u,y-.045,m*dx-.002,.042,c)
        for j in range(m):
            box(u+.001,y-.043,dx-.004,.038,"#dfecf2" if m==1 else "white")
            label(u+dx/2-.001,y-.024,"1" if m==1 else g[1:],8.7,c,True,"center")
            u+=dx
    u=.461
    for v,c in [(r["certified"],teal),(r["unproved"],ochre),(r["phase_only_lost"],violet)]:
        if v:
            w=.483*v/2816
            box(u,y-.045,w,.066,c)
            label(u+.5*w,y-.012,f"{v:,}",13,ink if c==ochre else "white",True,"center")
            u+=w
    label(.461,y-.071,["Bounds were too wide on all new waves. Original blends passed.",
                       "Two shared phases hide how the weights divide within each group."][i],10,slate)

box(.055,.114,.889,.204,soft)
label(.073,.282,"03    One prime shows what the summary forgot",13,ink,True)
ex=b["first_ambiguity"]
w=[v/S for v,e in ex["values"]]
lo,mid,hi=w
units=ceil((hi-lo)*S/(2*EPS))
label(.073,.236,f'Prime {ex["p"]:,}   /   B, mixture 1',11,slate,True)
label(.073,.197,"Moving 7/74 of the mass between the two",10.5,ink)
label(.073,.166,"modes at \u221247 leaves all block totals fixed.",10.5,ink)
label(.703,.282,f'{units:,} answer intervals needed',11,violet,True)
x1,x2=.455,.894
xm=x1+(x2-x1)*(mid-lo)/(hi-lo)
box(x1,.201,x2-x1,.007,violet)
for x,v,txt in [(x1,lo,"One end"),(xm,mid,"Measured truth"),(x2,hi,"Other end")]:
    box(x-.002,.192,.004,.024,teal if x==xm else violet)
    label(x,.235,txt,9.7,teal if x==xm else slate,True,"center")
    label(x,.167,f"{v:.6f}",11,ink,True,"center")
label(.055,.067,"With 36 pure wave templates the comparator certified all 5,632 answers on the same readings. E25 missed its full-coverage target.",11,ink,True)
label(.055,.034,r"64 primes above one million   /   Answer tolerance $2^{-16}$   /   Error per wave component $2^{-68}$   /   Equal totals allow different raw waves.",9.9,slate)
buf=BytesIO()
fig.savefig(buf,dpi=140,format="png",metadata={"Software":"E25"})
path=HERE/"phase.png"
if sys.argv[1:]==["--record"]:
    with path.open("xb") as f:
        f.write(buf.getvalue())
else:
    need(sys.argv[1:]==["--check"] and path.read_bytes()==buf.getvalue(),"image drift")
print("figure verified")
