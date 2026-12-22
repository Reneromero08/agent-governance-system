"""Check both fitted centers on all designs including the locator.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh checks297.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict both weights of an interior omitted prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 58.25 <= r < 60.25
OFF-FRAME: numerical transfer under supplied global and paired symmetries
"""

import json
from pathlib import Path
from geometry297 import SCAN,FITS,bank,kernel,dual,fresh,frozen,pin,save,check


def run():
    name = "wave297.json"
    wave = json.loads(Path(name).read_bytes())
    knots = bank()
    points = [(f["r"],kernel(f["r"])) for row in wave["rows"] for f in row["fits"]]
    result = []
    for m,q in [SCAN]+FITS:
        rows = frozen(m,q,knots)
        test = fresh(m,q)
        records = []
        for r,k in points:
            leak = max(b.leak(k) for b in rows)
            check(leak<1e-8,"coupling")
            records.append(dict(r=r,coupling=leak,**dual(test,k)[1]))
        print(m,len(records),max(x["coupling"] for x in records),min(x["live"] for x in records))
        result.append(dict(radius=m,records=records))
    save("checks297.json",dict(inputs={x:pin(x) for x in [name,"geometry297.py","checks297.py"]},
                              designs=result))


if __name__=="__main__":
    run()
