"""Read two circles from translates. Only translations and inversion act on points.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct finite arithmetic from the location of spatial reflection and a selected Euler factor
OFF-FRAME: full Gaussian parent, prime quadratic twists trivial on units, height and prime access
"""
from space import *
from reader import candidates,size
ctx.prec=352
Y=arb(8)
R=arb(1)/4
M=48
def word(b,l):
    # Send b/l to infinity by nearest Gaussian quotients and S.
    steps=[]
    while norm(l):
        den=norm(l)
        a,c=mul(b,(l[0],-l[1]))
        q=((2*a+den)//(2*den),(2*c+den)//(2*den))
        steps.append(acb(*q))
        x,y=mul(q,l)
        b,l=(-l[0],-l[1]),(b[0]-x,b[1]-y)
        need(norm(l)<den,"descent")
    need(norm(b)==1,"nonunit")
    return steps

def reduce_point(z,y,steps):
    for q in steps:
        w=z-q
        den=w.real*w.real+w.imag*w.imag+y*y
        z,y=-w.conjugate()/den,y/den
    # The bottom row is a unit multiple of (l,-b) by coprimality.
    need(y.contains(Y) and abs(y-Y)<arb("1e-70"),"height")
    return z

def table():
    val,two=source.energy(0)
    K=kernel(arb(get("odd")["center"]))
    co=[]
    amp=arb(0)
    for m in range(1,16):
        k=K(2*pi*arb(m).sqrt()*Y)
        for w in source.reps(m):
            c,d=val(w)
            z=Y*k*(two if m==2 else c+d)
            co.append((int(w.real),int(w.imag),z/2))
            amp+=abs(z)
    # Per-circle truncation and sampling errors for the base field.
    ratio=arb(6)**4/5**4*(-6*Y).exp()
    tail=3*Y*5**4*10**46*(-6*4*Y).exp()/(1-ratio)
    edge=amp*(2*pi*4*R*arb(1).sinh()+4).exp()
    alias=2*edge/(arb(M).exp()-1)
    def value(z):
        x=(acb(0,2*pi*z.real)).exp()
        y=(acb(0,2*pi*z.imag)).exp()
        a=[x**j for j in range(4)]
        b=[y**j for j in range(4)]
        return sum(t*((a[i]*b[j].conjugate()).real+(a[j]*b[i]).real) for i,j,t in co)
    return value,tail+alias

def read(l,n,value,fee):
    rows=field_data(l)
    offsets=[(acb(*b)/acb(*l),word(b,l),chi) for b,v,chi in rows]
    unit=sum(chi*(acb(0,2*pi*z.real)).exp() for z,w,chi in offsets)
    need(not unit.real.contains(0) and unit.imag.contains(0) and (unit.real**2).contains(n),"Gauss")
    charge=arb(0,(fee*arb(n).sqrt()).upper())
    out=[]
    for index,den in enumerate([arb(1),n*(Y**2+R**2)]):
        data=[]
        total=acb(0)
        for k in range(M):
            ray=acb(0,2*pi*k/M).exp()
            point=ray*R/den
            raw=sum(chi*value(reduce_point(z+point,Y/den,w) if index else z+point)
                    for z,w,chi in offsets)/unit.real
            data.append(box(raw))
            total+=raw*ray**4
        out.append(dict(signal=data,coefficient=rect(total/M+acb(charge,charge))))
    return out

if __name__=="__main__":
    value,fee=table()
    packets=[]
    bits=[]
    for l,p in zip(get("secret"),get("opening"),strict=True):
        n,={size(v) for v in candidates(p)}
        x=read(tuple(l),n,value,fee)
        packets.append(x)
        a,b=[unrect(row["coefficient"]) for row in x]
        im=(a*b).imag
        bits.append(1 if im>0 else -1 if im<0 else 0)
    record("curves",packets)
    record("bits",bits)
    print("registered",len(bits),"nonzero",sum(bool(i) for i in bits))
