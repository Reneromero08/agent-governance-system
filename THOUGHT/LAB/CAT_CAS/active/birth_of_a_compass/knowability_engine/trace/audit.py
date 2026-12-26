"""OFF-FRAME. Keep the labels, class information and answer keys outside readout.py.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import sys

from design import phase, KINDS, design, SIGMA
from source import TOP, sources, check, sample

HERE = Path(__file__).resolve().parent


def judge(data):
    raw = "\n".join(json.dumps(row) for row in data)
    proc = subprocess.run([sys.executable, "-B", str(HERE/"readout.py")], input=raw,
                          text=True, capture_output=True, check=True, timeout=30)
    return [json.loads(line) for line in proc.stdout.splitlines()]


def audit():
    t, rotate, signed = phase(2, 3, 4)
    fields, rows, messages, checks = [], [], [], []
    max_factor = max_direct = max_gas = 0.
    counts = {k: dict(clean=0, low_only=0, resolved=0, disk_extrema=0,
                      abstentions=0, largest_x_error=0., largest_y_error=0.)
              for k in KINDS}
    # Build target messages first, no labels sent. Compare the quotient and
    # the CatOS gas, then try each extremum of the projected error disk.
    for disc, k, h, f, g in sources(fields):
        lam = 2*math.cos(math.tau*k/h)
        for n in range(1, TOP+1):
            predicted = f[n] - (lam*f[n//2] if n%2 == 0 else 0)
            if n%4 == 0:
                predicted += 2*f[n//4]
            max_factor = max(max_factor, abs(float(g[n]-predicted)))
        for label, a in (("F", f), ("G", g)):
            pair = (lam, lam*lam-1) if label == "F" else (0., 1.)
            max_direct = max(max_direct, abs(float(a[1])-1),
                             abs(float(a[2])-pair[0]), abs(float(a[4])-pair[1]))
            values, residual = sample(a, complex(SIGMA, t))
            max_gas = max(max_gas, residual)
            baseline = "F" if a[4]-a[2]**2 < 0 else "G"
            row = dict(D=disc, k=k, h=h, label=label, lam=lam)
            rows.append(row)
            for kind, value in values.items():
                eps = Fraction(design(kind)["radius"])
                counts[kind]["resolved"] += int(baseline == label)
                # Freshly recompute the real-axis control for the same source.
                # No additional control is available to the main call.
                for name, direction in (("clean", 0), ("x-", -1), ("x+", 1),
                                        ("y-", -1j), ("y+", 1j), ("wide", 0),
                                        ("real", 0)):
                    v = value + direction*float(eps)/rotate
                    if name == "real":
                        v = sample(a, complex(SIGMA, 0))[0][kind]
                    messages.append([kind, SIGMA, 0 if name == "real" else t,
                                     str(eps*2 if name == "wide" else eps), v.real, v.imag])
                    checks.append((row, kind, name))
    check(max(max_factor, max_direct) < 1e-11 and max_gas < 1e-13, "source checks")
    answers = judge(messages)
    for (row, kind, name), ans in zip(checks, answers, strict=True):
        log = counts[kind]
        label, d = row["label"], KINDS[kind]
        x = row["lam"] if label == "F" else 0
        y = x*x-d if label == "F" else d
        if name in ("wide", "real"):
            check(ans is None, (kind, name, row))
            log["abstentions"] += 1
            continue
        check(ans["decision"] == label, (kind, name, row, ans))
        ex, ey = abs(ans["x"]-x), abs(ans["y"]-y)
        check(ex < 1/32 and ey < .9*d, (kind, name, ex, ey))
        log["largest_x_error"] = max(log["largest_x_error"], ex)
        log["largest_y_error"] = max(log["largest_y_error"], ey)
        if name == "clean":
            log["clean"] += 1
            log["low_only"] += int(ans["low_only"] == label)
            row[kind] = ans
        else:
            log["disk_extrema"] += 1
    for kind in KINDS:
        check(counts[kind]["resolved"] == len(rows) > 0, "resolved")
        check(any(r["D"] == -39 and r[kind]["low_only"] != r["label"]
                  for r in rows), "failed low control")
    return dict(fields=fields, rows=rows, counts=counts, messages=len(messages),
                worst_factor=max_factor, worst_coefficient=max_direct,
                worst_quotient=max_gas, through=TOP)


if __name__ == "__main__":
    data = audit()
    path = HERE/"results.json"
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            f.write(json.dumps(data, indent=2)+"\n")
    elif sys.argv[1:] != ["--check"] or data != json.loads(path.read_text()):
        raise ValueError("panel mismatch")
    print(data["counts"], data["worst_quotient"], len(data["rows"]))
    print("omissions", [r["D"] for r in data["fields"] if r["missing"]])
