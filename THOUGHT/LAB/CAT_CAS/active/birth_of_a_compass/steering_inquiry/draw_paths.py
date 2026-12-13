"""Plot the exhaustive three-measurement witness and one-bit follow-up.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from bank import read, seal


def chart(write=False):
    example, test = read("two_futures.json"), read("signal.json")
    w, h, s = 1460, 976, 2
    page = Image.new("RGB", (s*w, s*h), "#F9FAFC")
    d = ImageDraw.Draw(page)
    ink, muted, hair = "#182F44", "#4D6272", "#CBD8E1"
    green, orange, sky = "#006C60", "#A4441C", "#275985"
    fonts = Path("/usr/share/fonts/truetype/dejavu")

    def text(x, y, label, size, color=ink, bold=False, anchor="lm"):
        font = ImageFont.truetype(str(fonts/("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), s*size)
        d.text((x*s, y*s), str(label), font=font, fill=color, anchor=anchor)

    def box(x, y, width, height, color, radius=0):
        d.rounded_rectangle((s*x, s*y, s*(x+width), s*(y+height)), s*radius, fill=color)

    text(62, 56, "THE GEOMETRY OF KNOWABILITY    /    THREE READINGS", 20, green, True)
    text(60, 117, "One bit changes the first question", 51, ink, True)
    text(62, 181, "Both worlds have the same past, the same eight candidates and the same first panel.", 25, muted)
    text(62, 219, "Only the second panel changes. Each cell counts successful answer strings out of eight.", 25, muted)
    text(62, 297, "First site", 22, ink, True)
    for j in range(16):
        x = 230+j*73
        text(x+33, 297, j, 23, green if j in (4, 11) else muted, True, "mm")
        for row, data in enumerate(example["middle_values"]):
            value = data[j]
            y = 329+row*81
            color = green if value == 8 else ("#F7E6D7" if j in (4, 11) else "#E5ECF3")
            box(x, y, 65, 67, color, 9)
            text(x+33, y+33, value, 26, "white" if value == 8 else (orange if j in (4, 11) else ink), True, "mm")
    for row in range(2):
        text(62, 363+row*81, ["World A", "World B"][row], 25, ink, True)
    box(60, 520, 1340, 2, hair)
    text(60, 569, "A second observer can see the next panel and sends one bit.", 30, ink, True)
    text(60, 617, "Can it split both four-candidate groups left by site 4 into two equal pairs?", 26, muted)
    for j, (name, outcome) in enumerate((("No", 11), ("Yes", 4))):
        x = 60+682*j
        box(x, 664, 658, 94, "#E1F2EE" if j else "#E5EFF7", 12)
        text(x+25, 711, name, 27, green if j else sky, True)
        text(x+132, 711, f"Start at site {outcome}", 27, ink, True)
        text(x+624, 711, "8 / 8", 30, green, True, "rm")
    text(60, 816, "Without the bit", 22, muted, True)
    text(298, 816, f"{example['causal']} / 16", 30, orange, True)
    text(743, 816, "With the bit", 22, muted, True)
    text(947, 816, f"{example['full']} / 16", 30, green, True)
    total = test["summary"]["delivered"]
    both = test["summary"]["both"]
    text(60, 890, f"Across all 384 tested second panels, the bit gave {total:,} wins. The best fixed site gave {max(test['fixed']):,}.", 22, ink)
    text(60, 931, f"Both sites worked perfectly on {both} panels. The two worlds above were selected to expose the limit.", 21, muted)
    buf = BytesIO()
    page.resize((w, h), Image.Resampling.LANCZOS).save(buf, format="PNG")
    seal("paths.png", buf.getvalue(), write)


if __name__ == "__main__":
    chart()
