"""Real angular shells of one nonprincipal lattice, queried by exponent.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an arithmetic field and recover the prime actions missing from one nonprincipal theta wave
OFF-FRAME: quadratic ideals, Fourier-shell access, a fixed real angular normalization and an odd order at two
"""
from base import *
def sample(d,h,r):
    n=1<<r
    # 8n = (4x+y)^2 + D y^2. Keep one point modulo negation.
    z=0
    for y in range(isqrt(8*n//d)+1):
        b=8*n-d*y*y
        m=isqrt(b)
        if m*m!=b:
            continue
        for x in set([-m,m]):
            if (x-y)%4 or (y==0 and x<=0):
                continue
            a,t=1,0
            for _ in range(2*h):
                a,t=a*x-d*t*y,a*y+t*x
            z+=a
    den=8**h
    num=(10**6*z+den//2)//den
    need(abs(num*den-10**6*z)<=den,"sampling")
    return num
def make():
    import secrets
    panel=[[31,1],[47,2],[127,3],[151,2],[431,1],[503,2],[199,2],[167,2]]
    secrets.SystemRandom().shuffle(panel)
    return panel
if __name__=="__main__":
    r=int(sys.argv[1])
    if r==6:
        panel=load("secret") if "--check" in sys.argv else make()
        save("secret",panel)
        rows=[[sample(d,h,j) for j in range(1,7)] for d,h in panel]
    else:
        panel=load("secret")
        rows=load(f"observed{r-2}")
        for i in load(f"decision{r-2}")["request"]:
            rows[i].extend([None,sample(*panel[i],r)])
    save(f"observed{r}",rows)
