"""Transfer the first return to an odd prime. No hidden discriminant input.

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
import predict as model
guard(["odd"],"odd_forecast")
x=load("odd")
p=x["p"]
first,second=x["raw"]
h=1
while p**h*10**6<first-1:
    h+=1
need(abs(p**h*10**6-first)<=1,"weight")
# Given odd order >=3, a nonzero return on shell two forces order three.
v=(R(second,1)*2*p**h/10**6).unique_fmpz()
need(v is not None and v!=0,"return")
a=int(v)
b=2*p**(3*h)
d=b*b-a*a
need(d>0,"phase")
j=2
while j*j<=d:
    while d%(j*j)==0:
        d//=j*j
    j+=1
need(prime(d) and d%4==3,"discriminant")
model.P=p
model.N=2048
result=model.predict(dict(D=d,h=h,H=3,num=a,den=b))
save("odd_forecast",result)
