"""Two geometries. Signed area of transfer states and a spatial rejection test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify273.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive a shared invariant before opening either Fourier chain
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic synthesis, coherent readout and existing windows only
"""
from functools import cache
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from grade254 import load
from peel227 import save, mode


def render():
    import json
    from pathlib import Path
    data = json.loads(Path(__file__).with_name("sentinel273.json").read_bytes())
    proof = data["sharpened"]
    grade = load("grade273.json")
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

    label(50, 33, "COMPASS    /    STUDY 273", 19, jade, True)
    label(1550, 33, "ODD PICARD WAVES    /    SAME 76 LEVELS", 19, jade, True, "ra")
    label(48, 70, "What the wave preserves", 54, ink, True)
    label(50, 151, "Two Fourier chains can stretch and turn together while the signed area between their states stays fixed.", 24, gray)
    rect(44, 214, 1556, 628, white, 22)
    label(76, 239, "One transfer applied to both columns", 27, ink, True)
    label(1518, 244, "Illustration     (a, b)  \u2192  (b, 1.5b \u2212 a)", 21, gray, False, "ra")
    u, v = (1,0), (0,1)
    def transform(a, b):
        return (b, 1.5*b-a)
    for i, x in enumerate((300,800,1300)):
        y, k = 442, 77
        for z in range(-1, 2):
            stroke(x+z*k, y-123, x+z*k, y+123, line)
            stroke(x-150, y+z*k, x+150, y+z*k, line)
        def xy(w):
            return x+k*w[0], y-k*w[1]
        o = (x,y)
        p, q = xy(u), xy(v)
        t = (p[0]+q[0]-x, p[1]+q[1]-y)
        d.polygon([(2*a,2*b) for a,b in (o,p,t,q)], fill="#D4F2EB", outline="#6EB6A7", width=4)
        for point, color in [(p, jade), (q, rust)]:
            stroke(*o, *point, color, 4)
            dot(*point, 6, color)
        dot(*o, 5, ink)
        label(x, 591, ("Start", "One step", "Two steps")[i]+"    /    area +1", 22, ink, True, "mm")
        if i < 2:
            label(x+250, 428, "\u2192", 46, gray, False, "mm")
        u, v = transform(*u), transform(*v)

    rect(44, 655, 1556, 1030, white, 22)
    label(76, 680, "Can the Compass tell that two waves are present?", 28, ink, True)
    label(76, 729, "Absolute change in log contrast from height 7 to 8, with independent errors up to 0.012 per log", 22, gray)
    def axis(v):
        return 423+6400*v
    cut = data["pure_upper"]/data["scale"]
    lo = proof["measured_lower"]/data["scale"]
    hi = (proof["height7"][1]-proof["height8"][0]+data["pure_upper"])/data["scale"]
    for z in range(9):
        pos = axis(z/50)
        stroke(pos, 790, pos, 935, line)
        label(pos, 958, "%.2f"%(z/50), 19, gray, False, "mm")
    rect(axis(cut),782,axis(lo),935,"#FCF1D5")
    for y, title, low, high, desc, col in (
        (818, "One simple eigenwave", 0, cut, "0 to 0.048", jade),
        (895, "Equal sum of 4 and 5", lo, hi, "0.0581 to 0.1554", rust)):
        label(76,y,title,23,ink,True,"lm")
        rect(axis(low), y-25, axis(high), y+25, col, 6)
        label((axis(low)+axis(high))/2, y, desc, 21, white, True, "mm")
    label(76, 980, "The gap survives worst-case log errors. This test uses exact signed inputs and 80 spatial samples for four logs.", 21, gray)
    label(48, 1062, "%d/76 sign pairs recovered from six modes. The mixture test above uses a different instrument and just two levels."%grade["counts"]["paid"], 22, ink)
    buf = BytesIO()
    im.resize((1600,1130), Image.Resampling.LANCZOS).save(buf, format="PNG")
    return buf.getvalue()


if __name__ == "__main__":
    save("INVARIANT273.png", render(), mode())
