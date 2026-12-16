"""Show the actual phases, the fixed-time comparison grid and charged accuracy.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify272.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose angular order and complex sites without wave calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic design and model-based sign checks only
"""
from functools import cache
from io import BytesIO
from math import log, cos, sin, pi
from PIL import Image, ImageDraw, ImageFont
from grade254 import load
from peel227 import save, mode, need


def render():
    data = load("map272.json")["grid"]
    arms = load("score272.json")["arms"]
    design = load("design272.json")["winner"]
    ink, gray, jade, rust = "#102F43", "#465E70", "#006F65", "#B34316"
    line, paper, white = "#CDDEDE", "#F3F8F7", "#FFFFFF"
    im = Image.new("RGB", (3200, 2260), paper)
    d = ImageDraw.Draw(im)
    @cache
    def font(size, bold):
        name = "DejaVuSans" + ("-Bold" if bold else "") + ".ttf"
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/"+name, size*2)
    def label(x, y, txt, sz=21, color=ink, bold=False, anchor="la"):
        d.text((2*x, 2*y), txt, font=font(sz, bold), fill=color, anchor=anchor)
    def rect(x, y, xx, yy, c, r=0):
        d.rounded_rectangle((2*x, 2*y, 2*xx, 2*yy), 2*r, fill=c)
    def stroke(x, y, xx, yy, c, width=1):
        d.line((2*x, 2*y, 2*xx, 2*yy), fill=c, width=2*width)
    def dot(x, y, r, c):
        d.ellipse((2*x-2*r, 2*y-2*r, 2*x+2*r, 2*y+2*r), fill=c)
    label(50, 28, "COMPASS    /    STUDY 272", 19, jade, True)
    label(1550, 28, "76 PICARD LEVELS    /    THREE READINGS", 19, jade, True, "ra")
    label(48, 64, "Choosing where to measure before seeing the waves", 48, ink, True)
    label(50, 136, "Arithmetic chose order 40 and real part 9. Keeping the times and moving to 7 protected 16 more fits against noise.", 23, gray)

    rect(44, 200, 536, 773, white, 17)
    label(72, 226, "Two phase returns", 29, ink, True)
    label(72, 278, "Each time leaves one mode fixed", 22, gray)
    label(72, 309, "and turns the other nearly 180\u00b0.", 22, gray)
    for j, s in enumerate(design["sites"]):
        x, y, r = 173+j*234, 483, 87
        a = (-s["t"]*log(s["target"]/5)/2) % (2*pi)
        xx, yy = x+r*cos(a), y-r*sin(a)
        stroke(x-r-12, y, x+r+12, y, line)
        stroke(x, y-r-12, x, y+r+12, line)
        d.ellipse((2*(x-r), 2*(y-r), 2*(x+r), 2*(y+r)), outline=line, width=4)
        stroke(x, y, x+r, y, jade, 4)
        stroke(x, y, xx, yy, rust, 4)
        dot(x, y, 4, ink)
        dot(xx, yy, 9, rust)
        dot(x+r, y, 9, jade)
        label(x, 368, "Norm %d"%s["target"], 22, ink, True, "ma")
        label(x, 593, "%.1f\u00b0"%(a*180/pi), 25, rust, True, "ma")
        label(x, 635, "t = {:,.2f}".format(s["t"]), 20, gray, False, "ma")
    dot(87, 713, 7, jade)
    label(105, 713, "Fixed mode", 19, gray, False, "lm")
    dot(289, 713, 7, rust)
    label(306, 713, "Target mode", 19, gray, False, "lm")

    rect(556, 200, 1556, 773, white, 17)
    label(586, 226, "Guaranteed sign pairs at the same two times", 28, ink, True)
    label(586, 278, "Each cell counts fits out of 76. A dot marks a perfect score without noise.", 21, gray)
    label(586, 332, "\u03c3 / k", 18, gray, True, "lm")
    need(len(data) == 176, "Full grid")
    for row in data:
        k, s = row["order"], row["sigma"]
        x, y = 651+55*(k//4-1), 353+33*(s-4)
        if s == 4:
            label(x+25, 333, str(k), 18, ink if k==40 else gray, k==40, "mm")
        if k == 4:
            label(611, y+14, str(s), 19, ink if s in (7,9) else gray, s in (7,9), "mm")
        v = row["guaranteed"]
        a = v/76
        fill = tuple(round(lo*(1-a)+hi*a) for lo, hi in zip((239,246,245),(0,104,96)))
        text = ink if v < 40 else white
        if k == 40 and s in (7, 9):
            rect(x-2, y-2, x+53, y+31, rust, 5)
            fill = rust
        rect(x, y, x+51, y+29, fill, 3)
        label(x+25, y+14, str(v), 17, text, k == 40, "mm")
        if row["nominal"] == 76:
            dot(x+44, y+6, 2.3, text)
    label(586, 730, "Rows show the real part \u03c3. Columns show angular order k. Orange marks the two tests.", 19, gray)

    rect(44, 792, 1556, 1059, white, 17)
    label(72, 815, "Both signs correct", 26, ink, True)
    label(620, 825, "Guaranteed at \u00b10.012 per log", 20, gray)
    label(1260, 825, "No added noise", 20, gray)
    for j, (tag, title) in enumerate([("prior","Study 271    /    earlier times"),
            ("primary","Frozen design    /    k 40, \u03c3 9"), ("old_sigma","Control    /    k 40, \u03c3 7")]):
        y = 890+58*j
        rec = arms[tag]["all"]
        n = rec["paid"]["both"]["correct"]
        u = rec["nominal"]["both"]["correct"]
        label(72, y, title, 22, ink, tag != "prior", "lm")
        rect(520, y-12, 1090, y+12, "#DFEBEE", 3)
        rect(520, y-12, 520+570*n/76, y+12, "#73939F" if j == 0 else jade, 3)
        label(1115, y, "%d / 76"%n, 22, ink, True, "lm")
        label(1340, y, "%d / 76"%u, 22, ink, True, "mm")
    label(50, 1081, "Numerical fits. The grid is retrospective. Eight infinite-wave windows are checked separately in the report.", 21, gray)
    buf = BytesIO()
    im.resize((1600, 1130), Image.Resampling.LANCZOS).save(buf, format="PNG")
    return buf.getvalue()


if __name__ == "__main__":
    save("GEOMETRY272.png", render(), mode())
