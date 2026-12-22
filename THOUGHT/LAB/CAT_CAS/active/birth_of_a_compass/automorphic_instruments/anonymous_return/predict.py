"""Make off-lattice predictions without reading any opposite-bank test values.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer partner, center, shift polynomial and periodic remainder from two anonymous banks of complex values
OFF-FRAME: finite reflection search, bounded polynomial and Fourier families, canonical gamma interpolator, high precision
"""
from learn import *
guard(["fit","new"],"prediction")
answer=[]
for record,measurements in zip(load("fit"),load("new"),strict=True):
    if record["selected"] is None:
        answer.append(None)
        continue
    option=record["options"][record["selected"]]
    law=option["model"]
    f,h,terms=unpack_law(law)
    responses=[]
    for z,u in zip(targets,measurements,strict=True):
        bare=f(z)
        predicted=bare*sum(a*wave(z,h,j) for j,a in terms)
        responses.append(dict(ratio=enc(predicted),value=enc(predicted*unpack(u)),
                              constant=enc(bare*dec(law["base"])*unpack(u))))
    answer.append(dict(j=option["j"],b=option["b"],responses=responses))
save("prediction",answer)
print("committed",sum(1 for x in answer if x)*len(targets))
