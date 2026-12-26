"""Transfer the tangent law to twisted heat on a circle.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from kernel import U, A, R, PI, real, GAP, receipt, check


def observation(d,j):
    z = j*A
    a = PI**2*d/(4*z*U)
    def tail(k,b):
        return (-b*k*k).exp()/(1-(-b*(2*k+1)).exp())
    # Signed direct heat contains both orientations.
    h = 1+2*sum((-1)**n*(-a*n*n).exp() for n in range(1,145))
    h += R(0,(2*tail(145,a)).upper())
    direct = h*PI.sqrt()/(4*R(z).sqrt())
    x = R(U)/d
    dual = x.sqrt()*(sum((-x*z*n*n).exp() for n in (1,3,5))
                     +R(0,tail(7,x*z).upper()))
    check(direct.overlaps(dual) and abs(direct-dual)<R(2)**-450,"circle")
    return direct


def challenge(t):
    a,m,b = [[observation(d,j) for j in (1,2)] for d in (t-1,t,t+1)]
    w = (b[0]-m[0])/(b[0]-a[0])
    blend = [w*u+(1-w)*v for u,v in zip(a,b)]
    check(w>0 and w<1 and 0 in blend[0]-m[0],"first reading")
    x = R(U)/t
    z = A*x
    c = (1/(2*z)-2)/(1/(2*z)-1)
    def score(y):
        return ((y[1]-m[1])*(2*z).exp()-c*(y[0]-m[0])*z.exp())/x.sqrt()
    values = [score(v) for v in (a,b,blend)]
    check(min(values)>real(GAP) and 0 in score(m),"transferred separation")
    check(a[1]/a[0]<m[1]/m[0]<b[1]/b[0],"ratio order")
    simple = blend[1]/blend[0]-m[1]/m[0]
    check(0 not in simple,"ratio comparison")
    # The ratio by itself has another exact rival via positive interpolation.
    y = m[1]/m[0]
    p,q = a[1]-a[0]*y,b[1]-b[0]*y
    v = q/(q-p)
    check(0<v<1 and 0 in v*p+(1-v)*q and
          0 not in v*a[0]+(1-v)*b[0]-m[0],"ratio-only collision")
    print(t,float(w),float(simple),float(values[2]),float(v))
    return dict(t=t,weights=[float(w),float(v)],scores=list(map(float,values)),
                ratio_gap=float(simple),first=list(map(float,m)),
                rival=list(map(float,blend)))


if __name__=="__main__":
    receipt("circle.json",[challenge(t) for t in (5000,8000)])
