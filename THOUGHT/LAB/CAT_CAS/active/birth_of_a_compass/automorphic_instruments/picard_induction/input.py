"""Write disjoint observer inputs, independently of the geometric computation.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the prime square without a local recurrence in the spatial reconstruction
OFF-FRAME: inherited occupied Picard windows, growth, parity and full level inversion
"""
from common import *
import source
source.files.extend([("../picard_clock/odd","../picard_clock/fourth",2+1j)]+
    [("../picard_"+j+"/odd","../picard_"+j+"/even",2+1j) for j in
     ["completion","twist","registration"]])
def charts(i):
    w,c,_=source.files[i]
    need(get(w)["center"]==get(c)["center"],"spectral key")
    return [source.table(c),source.table(w)]
if __name__=="__main__":
    record("centers",[get(c)["center"] for w,c,_ in source.files])
    for n in masks:
        record("mask"+str(n),[[[[x,y,*box(z)] for (x,y),z in d.items()
                                 if norm((x,y))%n] for d in charts(i)] for i in range(7)])
