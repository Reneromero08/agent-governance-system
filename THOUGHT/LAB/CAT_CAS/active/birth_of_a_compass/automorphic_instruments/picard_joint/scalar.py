"""Rational obstruction for every complex row on two angular orders.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide joint equality of two infinite angular gases at a common complex argument
OFF-FRAME: occupied full-level Gaussian windows, normalized Hecke branches, supplied angular laws and reciprocal root bounds
"""
from pathlib import Path
from fractions import Fraction as Q
import json,sys
def test(ok,msg):
    if not ok:
        raise ValueError(msg)
def data(name):
    a=json.loads(Path("../picard_unpaired/"+name+".json").read_text())
    test(a["center"]=="64.64224840134801","spectrum")
    return {(i,j):(Q(l,a["scale"]),Q(u,a["scale"])) for i,j,l,u in a["rows"]}
W,E=data("odd"),data("cosine")
def check(I,a,b):
    test(Q(a)<=I[0]<=I[1]<=Q(b),"bound")
check(E[4,1],"-0.119","-0.118")
check(E[17,0],"-0.993","-0.992")
check(W[2,1],"-0.012","-0.011")
check(W[3,2],"-0.867","-0.866")
check(W[4,1],1,1)
check(E[2,1],"-1.13","-1.12")
check(E[3,2],".066",".067")
dl,du=Q(".99"),Q("1.01")
test(dl**2<Q(".118")**2+Q(".992") and du**2>Q(".119")**2+Q(".993"),"d")
def axis(i,j):
    p=i*i+j*j
    a,b=i*i-j*j,-2*i*j
    return Q(2*(a*a-b*b),p*p),abs(Q(2*a*b,p*p))
u,s=axis(2,1)
v,t=axis(3,2)
z,r=axis(4,1)
test((u,v,z)==(Q(-14,25),Q(-238,169),Q(322,289)),"directions")
test(-2<v<u<z<2,"order")
# |f(v)|, |f(z)| <= 1. Affine interpolation, including extrapolation.
for j in (-2,2):
    test(abs(j-v)+abs(j-z)<2*(z-v),"hull")
rho=(u-v)/(z-u)
test(0<rho<Q(".51"),"exceptional norm")
def amp(p,a,b):
    test(Q(a)**4<Q(1,p**9)<Q(b)**4,"quarter power")
    return Q(a),Q(b)
_,x5=amp(5,".0267",".0268")
l13,x13=amp(13,".00311",".00312")
l17,_=amp(17,".00170",".00171")
def upper(C,H,x,sine,visibility):
    test(C+du*H<2,"unit roots")
    a=4*du*H*x*sine*visibility
    b=16*C*du*H*x*x
    rem=Q(16,3)*x**3/(1-x)
    return a+b+rem
A=upper(Q("1.13"),Q(".012"),x5,s,1)
B=4*dl*Q(".866")*l13*t
D=4*dl*l17*r
F=upper(Q(".067"),Q(".867"),x13,t,rho)
test(A<min(B,D),"generic")
test(F<D,"annihilator")
out=dict(local5=str(A),first13=str(B),first17=str(D),special13=str(F),rho=str(rho))
print("local5, first13, first17, special13, rho",*[float(Q(y)) for y in out.values()])
p=Path("scalar.json")
if "--check" in sys.argv:
    test(out==json.loads(p.read_text()),"drift")
else:
    with p.open("x") as f:
        f.write(json.dumps(out,indent=2)+"\n")
