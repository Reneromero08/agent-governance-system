"""Single-packet circle registration and held-out forecasting. No arithmetic imports.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection geometry from unpaired field values and transfer to new arithmetic
OFF-FRAME: Gaussian parent, unit-invariant quadratic twists, calibrated coordinates and spatial values
"""
import numpy as np
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import get,record,protect,need

theta=np.arange(64)*(2*np.pi/64)
heights=np.arange(120,193)/8

def circle(x):
    return np.tile(x,64//len(x))

def invert(logs,value):
    # Local inverse polynomial on eight contiguous samples.
    j=int(np.clip(np.argmin(abs(logs-value))-3,0,len(logs)-8))
    u=logs[j:j+8]
    need(min(u)<=value<=max(u),"out of patch")
    t=(u-value)/(max(u)-min(u))
    return np.linalg.solve(np.vander(t,8,increasing=True),heights[j:j+8])[0]

def model(y,s,m):
    a,b,k,c,d=m
    return ((c+d*s**k)/y**b)**(1/a)

def lower(h,s,m):
    a,b,k,c,d=m
    return ((c+d*s**k)/h**a)**(1/b)

def fit(p):
    hi=np.array([[circle(v) for v in r] for r in p["high"]])
    lo=np.array([[circle(v) for v in r] for r in p["low"]])
    rms=lambda x:np.log(np.mean(x*x,axis=2))/2
    u,v=rms(hi),rms(lo)
    y=np.repeat([1/13500,1/15200],5)
    s=np.tile(np.arange(5)/48,2)
    h=np.array([invert(u[:,j],r[j]) for r in v for j in range(5)])
    fits=[]
    for a in [-2,-1,1,2]:
        for b in [-2,-1,1,2]:
            z=h**a*y**b
            for k in range(5):
                if k:
                    t=s**k
                    d=(z-z.mean())@(t-t.mean())/sum((t-t.mean())**2)
                    c=z.mean()-d*t.mean()
                else:
                    c,d=z.mean(),0.
                m=[a,b,k,c,d]
                e=np.max(abs(model(y,s,m)/h-1))
                fits.append((e,abs(a)+abs(b)+k,m))
    fits.sort()
    err,_,raw=fits[0]
    m=raw[:3]+[round(x) if abs(x-round(x))<.1 else x for x in raw[3:]]
    # Detect the strongest nonzero harmonic of the first noncentral ring.
    spectra=np.fft.rfft(lo[:,1])/64
    mode=int(np.argmax(np.mean(abs(spectra[:,1:]),axis=0)))+1
    angles=[]
    for i,w in enumerate(spectra[:,mode]):
        j=np.argmin(abs(heights-h[i*5+1]))
        z=np.fft.rfft(hi[j,1])[mode]/64
        angles.append([w/z,w/z.conjugate()])
    direct,reverse=np.angle(np.mean(angles,axis=0))/mode
    return dict(map=m,raw=raw,mode=mode,offset=[direct,-reverse],registered=h.tolist(),
                fit=err,second=fits[1][0],flat=next(e for e,_,r in fits if r[2]==0),
                same=next(e for e,_,r in fits if r[0]*r[1]<0))

def hypotheses(v,r,t):
    z=np.fft.fft(circle(v))/64
    a,b=r["offset"]
    return (np.exp(1j*np.outer(np.r_[t+a,b-t],np.fft.fftfreq(64)*64))@z).real.reshape(2,-1)

def ask(r,v):
    choices=np.array([hypotheses(z,r,theta) for z in v])
    gap=abs(choices[:,0]-choices[:,1])
    i,j=map(int,np.unravel_index(gap.argmax(),gap.shape))
    h=[3.25,4,5,8][i]
    return dict(index=j,height=h,y=lower(h,1/8,r["map"]),gap=gap[i,j],
                fixed=gap[0,0],pred=choices[i,:,j].tolist())

def decide(q,x):
    a,b=q["pred"]
    return dict(which=int(abs(x-b)<abs(x-a)),margin=abs(abs(x-a)-abs(x-b)))

def held(r,d,v):
    return dict(y=lower(3.75,.1,r["map"]),peak=max(map(abs,v)),which=d["which"],
                pred=hypotheses(v,r,theta[:16]+np.pi/96).tolist())

if __name__=="__main__":
    tag=sys.argv[1]
    func,inputs={"fit":(fit,["open"]),"ask":(ask,["fit","upper"]),
                 "sense":(decide,["ask","reply"]),"held":(held,["fit","sense","fresh"])}[tag]
    np.fft.rfft(np.ones(64))
    np.linalg.solve(np.eye(2),np.ones(2))
    protect(inputs,tag)
    ans=[func(*row) for row in zip(*map(get,inputs),strict=True)]
    record(tag,json.loads(json.dumps(ans)))
    print(tag,len(ans))
