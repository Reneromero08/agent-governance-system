"""Post-trial decomposition of paired errors on shared levels only.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh parts298.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast which omitted Gaussian prime coordinates will transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 60.30 <= r < 62.30
OFF-FRAME: prospective numerical stability test under supplied automorphy
"""

from verify298 import load,save,json,Path,check,pin,TOL


def run():
    match = json.loads(Path("overlap298.json").read_bytes())
    forecasts,refs = map(load,["values298.json","answers298.json"])
    rows = []
    for j,(i,k) in enumerate(match["indices"]):
        row = []
        for n,norm in enumerate(forecasts["norms"]):
            terms = []
            for f in forecasts["rows"][i]["fits"]:
                for t in refs["rows"][k]["fits"]:
                    mean = abs(f["even"]["full"][n]-t["even"][n])
                    odd = f["odd"]["full"][n]
                    gap = abs(f["anchor_gap"]*odd-t["anchor_gap"]*t["odd"][n])
                    terms.append((mean+gap,mean,gap,f["anchor_gap"],abs(odd-t["odd"][n])))
            error,mean,gap,anchor,odd = max(terms)
            check(abs(match["errors"]["pair"][j][n]-error)<1e-12,"paired identity")
            row.append(dict(norm=norm,error=error,mean=mean,gap=gap,anchor=anchor,odd=odd))
        rows.append(row)
    for r,data in zip(match["levels"],rows,strict=True):
        if data[4]["error"]>=TOL:
            print(r,data[4])
    save("parts298.json",dict(inputs={k:pin(k) for k in ["values298.json","answers298.json",
                  "overlap298.json","parts298.py"]},levels=match["levels"],rows=rows))


if __name__=="__main__":
    run()
