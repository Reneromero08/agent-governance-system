"""Render the 36 sealed decisions from the raw records. No optimization or new labels."""
from math import sqrt
from .circuits import HERE, PANELS, read, require, TOL


def render():
    predicted = read(HERE/"predictions.json")
    observed = read(HERE/"outcomes.json")
    lines = ["# Q57 · All 36 paired decisions", "",
             "Research-Gate: diagnostic table for the single qch-recovery/001 draw.", "",
             "[Interpretation and bill](README.md) · [Forecasts](predictions.json) · [Decoder](outcomes.json)", "",
             "Each row uses one fresh encoder. The masks list lost sites, numbered from zero. "
             "A and B are half a ring apart. The choice uses the two forecasts. "
             "F is the overlap with the original Bell pair after decoding. "
             "Gap is the absolute difference between decoded scores in percentage points. "
             "Rows are in draw order. Indices match the JSON.", ""]
    for name in PANELS:
        lines.extend(["## "+name, "",
            "| Case | Lost A | Lost B | Forecast A | Forecast B | Choice | Decoded A | Decoded B | Gap |",
            "| ---: | --- | --- | ---: | ---: | :---: | ---: | ---: | ---: |"])
        for p,y in zip(predicted[name]["marginal"]["base"],observed[name]["base"],strict=True):
            require(p["gates"]==y["gates"] and p["masks"]==y["masks"],"input mismatch")
            a,b = [", ".join(map(str,k)) for k in p["masks"]]
            u,v = [x["f"] for x in p["answers"]]
            x,z = [sum(r["real"][k] for k in (0,3,12,15))/2 for r in y["answers"]]
            require(max(abs(u-x),abs(v-z))<TOL,"wrong score")
            for f,g in zip(p["answers"],y["answers"]):
                err = sqrt(sum((s-t)**2 for k in ("real","imag") for s,t in zip(f[k],g[k])))
                require(err<=TOL, "wrong channel")
            pick = "AB"[int(v>u)]
            require(pick=="AB"[p["choice"]]=="AB"[int(z>x)], "choice disagreement")
            lines.append(f"| {p['index']} | {a} | {b} | {u:.6f} | {v:.6f} | {pick} | "
                         f"{x:.6f} | {z:.6f} | {100*abs(z-x):.4f} |")
        lines.append("")
    return "\n".join(lines)


if __name__=="__main__":
    body = render()
    path = HERE/"DECISIONS.md"
    if not path.exists():
        with path.open("x", encoding="utf8") as out:
            out.write(body)
    require(body==path.read_text(), "table drift")
    print("36 paired decisions checked")
