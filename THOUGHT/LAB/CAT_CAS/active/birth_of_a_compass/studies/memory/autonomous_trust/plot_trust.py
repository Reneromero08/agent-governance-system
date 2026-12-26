"""Draw the two switch responses using the measured priors before each event.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
"""
from trust_source import check, digest, read, seal
from run_study import SCORES


def run(write=False):
    check(digest("scores.json") == SCORES, "Different switch study")
    data = read("scores.json")["switches"]
    x = lambda t: 104+24*t
    y = lambda value: 630-570*value
    teal, clay, grey = "#007769", "#b9431e", "#66748a"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 630" width="1120" height="630" role="img">',
           '<title>Compass trust after a hidden change in routing</title>',
           '<desc>At a restored connection the mean weight rises from .22 to .76. '
           'After a swap it falls from .77 to .24. Two readings leave it close to .50.</desc>',
           '<rect width="1120" height="630" rx="16" fill="#f9faf7"/>',
           '<g font-family="DejaVu Sans" fill="#192b3e">']

    def text(a, b, s, size=17, color="#192b3e", bold=False, anchor="start"):
        svg.append(f'<text x="{a}" y="{b}" font-size="{size}" fill="{color}" '
                   f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">{s}</text>')

    text(44, 53, "How quickly does trust follow the evidence?", 32, bold=True)
    text(44, 88, "Mean message weight before each event. The reader gets no signal that routing changed.", 19)
    for i in range(2, 9):
        v = i/10
        h = y(v)
        svg.append(f'<path d="M104 {h}H848" stroke="#d7dfdf"/>')
        text(86, h+6, f"{v:.1f}", color=grey, anchor="end")
    for i in (0, 4, 8, 12, 16, 20, 24, 28, 31):
        text(x(i), 549, str(i), color=grey, anchor="middle")
    text(476, 581, "Events observed since the switch", 18, anchor="middle")
    for line, color, label in (("connected", teal, "Restored"), ("swapped", clay, "Swapped")):
        rows = [row for row in data if row["line"] == line]
        check([r["elapsed"] for r in rows] == list(range(32)), "Missing point")

        def points(arm, offset=0):
            return [f'{x(i)},{y(r[arm]["mean"]+offset*r[arm]["se"]):.3f}' for i, r in enumerate(rows)]

        shade = " ".join(points("online", 1)+points("online", -1)[::-1])
        svg.append(f'<polygon fill="{color}" opacity=".17" points="{shade}"/>')
        for arm, style in (("pair", f'stroke="{grey}" stroke-width="2" stroke-dasharray="5,6"'),
                           ("online", f'stroke="{color}" stroke-width="4"')):
            svg.append(f'<polyline fill="none" {style} points="{" ".join(points(arm))}"/>')
        for i in (0, 31):
            value = rows[i]["online"]["mean"]
            svg.append(f'<circle cx="{x(i)}" cy="{y(value)}" r="6" fill="{color}"/>')
        text(874, y(value)+6, f"{label}  {value:.2f}", 20, color, True)
    text(874, y(.5)+6, "Two readings", 19, grey, True)
    text(44, 614, "Bands show one standard error across 16 stream pairs. Both dashed curves stay near one half.", 16, grey)
    svg += ["</g>", "</svg>"]
    seal("switches.svg", ("\n".join(svg)+"\n").encode("ascii"), write)


if __name__ == "__main__":
    run()
