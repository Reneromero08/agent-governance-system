"""Pure forecasts published before reading any packet.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish radial signatures from arithmetic by reusing spatial wave samples
OFF-FRAME: supplied Picard windows, cosine sector, calibrated spatial grids and coherent channel gains
"""
from base import *
def run():
    candidate=[]
    for i,h,lo,hi in get("../theta_overlap/radial")["bounds"][:35]:
        r=arb(centers()[i])+ball("1e-10")
        z=(1+4*(85+h)/((84+h)**2+r**2))*(1+ball("4.2e-10"))
        c=table(paths[i])[1,1]+ball("1e-8")
        def scaled(x):
            return [-ceil(-x*10**24),ceil(x*10**24)]
        candidate.append([i,h,[-ceil(-arb(lo)*10**24),ceil(arb(hi)*10**24)],scaled(z),scaled(c)])
    record("templates",candidate)
if __name__=="__main__":
    run()
