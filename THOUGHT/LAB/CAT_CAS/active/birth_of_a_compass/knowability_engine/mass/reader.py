"""Only the public schedule, dyadic weights and anonymous raw tape enter.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from design import C,R,OUT,STEP,correction,site,load,save,require
from flint import arb_mat


def transform(entry,sites,decoder):
    coords=[]
    require(len(entry)==len(sites),"length")
    for j,(k,a,b) in zip(sites,entry):
        v=correction(site(j))*(C(a,b)*R(2)**(k-32))
        coords.extend([[v.real],[v.imag]])
    y=decoder*arb_mat(coords)
    estimates=[]
    for i in range(y.nrows()):
        x=y[i,0]*OUT
        z=int((x+R(1)/2).floor().unique_fmpz())
        require(abs(x-z)<1,"output bound")
        estimates.append(z)
    return estimates


if __name__=="__main__":
    schedule=load("schedule")
    decoder=arb_mat([[R(w)/STEP for w in row] for row in load("inverse")])
    out=[transform(entry,schedule["sites"],decoder) for entry in load("left")]
    save("answers",out)
    print(len(out),"decoded fields per packet",len(out[0]))
