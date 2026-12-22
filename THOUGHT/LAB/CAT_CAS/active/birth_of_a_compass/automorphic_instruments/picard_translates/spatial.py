"""Measure the spatial projection by translated jets and geometric return.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-channel Picard direction from spatial translation and modular inversion
OFF-FRAME: occupied full-level Gaussian waves, registered order four, bounded degree and frequency search
"""
from radial import *
from flint import acb_poly
sys.path.insert(0,str(Path("../picard_induction").resolve()))
from input import charts,source
ctx.prec=336

def groups(i):
    C,W=charts(i)
    a=source.files[i][2]
    h=int(a.real),int(a.imag)
    need(W[h]==1,"anchor")
    d=(C[h]*C[h]-C[norm(h),0]).sqrt()
    need(d>0,"coprime normalization")
    table={}
    for x in range(1,23):
        for y in range(23):
            n=x*x+y*y
            if n>484:
                continue
            key=max(x,y),min(x,y)
            c=C[key]
            b=d*W[key]*(1 if x>y else -1) if 0<y!=x else arb(0)
            table.setdefault(n,[]).append((x,y,c+b,c-b))
    return [(2*pi*arb(n).sqrt(),row) for n,row in sorted(table.items())]

def reduce(z,y):
    A,B,c=map(acb,(0,1,0))
    for _ in range(24):
        z-=acb(round(float(z.real)),round(float(z.imag)))
        d=z.real*z.real+z.imag*z.imag+y**2
        if float(d)>=1-1e-12:
            need((A*B+c*c).contains(0) and abs(A)+abs(B)<arb("1.0001")
                 and abs(c)<arb(".5001"),"null path")
            return z,y,A,B,c
        l=(z*B+z.conjugate()*A-2*c*y)/d
        A,B,c=-B+z.conjugate()*l,-A+z*l,c+y*l
        z,y=-z.conjugate()/d,y/d
    raise ValueError("reduction")

def jet(z,Y,K,T):
    z,y,A,B,c=reduce(z,Y)
    scales=[c*c*c*c,c*c*c,c*c/2,c/6,arb(1)/24]
    I=acb(0,1)
    def powers(g):
        return [g*j for j in range(23)]
    gx=powers(I*pi*y*(A+B))
    gy=powers(pi*y*(B-A))
    ex=[a.exp() for a in powers(2*pi*I*z.real)]
    ey=[a.exp() for a in powers(-2*pi*I*z.imag)]
    def pair(g,e):
        h=g*g
        return e.real*(P0+h*(P2+h*P4))+I*e.imag*g*(P1+h*P3)
    u,v=acb(0),acb(0)
    for f,row in T:
        a,b,d,t,h=K(f*y,True)
        P0,P1,P2,P3,P4=[l*r for l,r in zip(scales,
            (h-4*t+6*d-4*b+a,t-4*d+6*b-4*a,d-4*b+6*a,b-4*a,a))]
        for x,j,p,m in row:
            h=(pair(gx[x]+gy[j],ex[x]*ey[j])+
               pair(-gx[j]+gy[x],ex[j].conjugate()*ey[x]))/2
            u+=p*h
            v+=m*h
    err=tail(y)
    return [h*24*y/pi**4+err for h in (u,v)]

def reps(a):
    q=norm(a)
    b=-a[0]*pow(a[1],-1,q)%q
    R={min(j*b**k%q for k in range(4)) for j in range(1,q)}
    need(4*len(R)==q-1 and (b*b+1)%q==0,"units")
    return [acb(r)/acb(*a) for r in sorted(R)]

def vertical(a,T):
    for f,row in T:
        u,v,w=acb(0),acb(0),acb(0)
        for x,y,p,m in row:
            h=acb(x,-y)**4
            u+=p*h
            if not divides(a,(x,y)):
                v+=p*h
                w+=m*h
        yield f,u,v,w.conjugate()

def integrate(row,start,dt):
    poly=acb_poly(row)
    out=[]
    for j in angles:
        z=acb(0,dt*j/2).exp()
        out.append(rect(poly(z)*z**start*dt+noise("1e-20")))
    return out

def panel(a,K,T):
    q=norm(a)
    k,dt=step(q)
    end=ceil(4/dt)
    V=list(vertical(a,T))
    F,G,H={},{},{}
    for j in range(end+1):
        y=(dt*j).exp()
        p,m,n=acb(0),acb(0),acb(0)
        for f,u,v,w in V:
            h=K(f*y,False)
            p+=u*h
            m+=v*h
            n+=w*h
        e=tail(y)
        F[j],G[j],H[j]=[y**5*z+e for z in (p,m,n)]
        if not j:
            need(F[j].imag.contains(0),"real center")
        else:
            F[-j]=F[j].conjugate()
    R=reps(a)
    for j in range(-k,1):
        cuts=[jet(z,(j*dt).exp(),K,T) for z in R]
        for b,M in enumerate([G,H]):
            h=sum(t[b] for t in cuts)
            t=((q-1)*F[j]-4*(h.conjugate() if b else h))/q
            if j:
                M[j]=t
            else:
                need(t.overlaps(M[j]),"translation "+str((q,b,t,M[j])))
    for w,M in [(phase(a),G),(phase(a).conjugate(),H)]:
        for j in range(-k,end+1):
            shift=F.get(j+2*k,noise("1e-45"))
            t=w*w*M[j].conjugate()+arb(q-1)/q*(shift.conjugate()-w*w*F[j].conjugate())
            if j==-k:
                need(t.overlaps(M[j]),"seam "+str((q,t,M[j])))
            else:
                M[-2*k-j]=t
    return [integrate([L[j] for j in range(min(L),end+1)],min(L),dt) for L in [F,G,H]]

if __name__=="__main__":
    i=int(sys.argv[1])
    certify()
    K=kernel(arb(get(source.files[i][0])["center"]))
    T=groups(i)
    result=[]
    for a in split[::2]:
        f,g,h=panel(a,K,T)
        if not result:
            result.append(f)
        else:
            need(all(unrect(x).overlaps(unrect(y)) for x,y in zip(f,result[0])),"full wave")
        result.extend([g,h])
        print(i,norm(a),"both seams pass",flush=True)
    record("wave"+str(i),result)
