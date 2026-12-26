"""Plot the measured schedules, tradeoffs and four-purchase challenge.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
"""
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from tapes import check_file, read


def chart(write=False):
    atlas = read("atlas.json")
    late = read("late.json")
    repair = read("repair.json")["summary"]
    tied = read("repair_audit.json")["counts"]
    s = 2
    w, h = 1440, 960
    page = Image.new("RGB", (w*s, h*s), "#FAFBFD")
    d = ImageDraw.Draw(page)
    navy, muted, teal, brick = "#102C43", "#455F74", "#007466", "#AC4824"
    grey, line = "#E1E9ED", "#C6D4DC"
    fonts = Path("/usr/share/fonts/truetype/dejavu")

    def text(x, y, t, size, color=navy, bold=False, anchor="lm"):
        font = ImageFont.truetype(str(fonts/("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), s*size)
        d.text((x*s, y*s), str(t), fill=color, font=font, anchor=anchor)

    def box(x, y, width, height, color, r=0):
        d.rounded_rectangle((x*s, y*s, (x+width)*s, (y+height)*s), r*s, fill=color)

    text(60, 53, "WHAT THE COMPASS REMEMBERS", 20, teal, True)
    text(60, 111, "Which past disagreements still matter?", 45, navy, True)
    text(60, 168, "Each filled square marks an age that can rule out a candidate. Age 0 is the newest reading.", 24, muted)
    text(60, 240, "Memory policy", 22, navy, True)
    text(925, 240, "Predictive states", 22, navy, True, "mm")
    text(1230, 240, "Policies supported", 22, navy, True, "mm")
    for i in range(10):
        text(312+45*i, 240, i, 20, muted, True, "mm")
    box(60, 268, 1320, 2, line)
    for j, (name, k, color) in enumerate((("Last three", 7, navy), ("Last nine", 511, navy),
                                            ("Ages 0, 2, 5", 37, teal), ("Age 9 alone", 512, navy))):
        y = 305+60*j
        text(60, y, name, 23, color, True)
        for i in range(10):
            box(296+45*i, y-16, 32, 32, color if (k >> i & 1) else grey, 5)
        state = atlas["states_per_mask"][k]
        possible = atlas["examples"][str(k)]["reproduces"]
        count = 1024 if possible == "all" else len(possible)
        text(925, y, f"{state:,}", 26, color, True, "mm")
        text(1230, y, f"{count:,}", 26, color, True, "mm")
    box(60, 535, 1320, 105, "#E3F2EE", 14)
    text(86, 569, f"Together the five learned policies need {atlas['joint']['states']} states per rule.", 27, teal, True)
    text(86, 608, f"One 60-byte message supported {len(late['supported'])} policies. The recipient changed policies on {late['switched_paths']} of {late['adaptive']} adaptive paths.", 21, navy)
    text(60, 696, "When memory was uncertain, could the observer fix it?", 29, navy, True)
    for j, (field, title, color) in enumerate((("seek", "Target the gap", brick), ("split", "Split candidates", navy),
                                               ("reachable", "Best with hindsight", teal))):
        y = 759+j*59
        text(60, y, title, 22, color, True)
        for i in range(repair["cases"]):
            box(333+i*30, y-14, 24, 28, color if i < repair[field] else grey, 3)
        text(900, y, str(repair[field])+" / "+str(repair["cases"]), 22, color, True)
    box(1028, 743, 2, 150, line)
    text(1065, 768, f"{tied['all_tied']} of {tied['seek_purchases']}", 34, brick, True)
    text(1065, 815, "targeted decisions tied", 21, muted)
    text(1065, 847, "all 16 sites. The score", 21, muted)
    text(1065, 879, "gave no preference.", 21, muted)
    text(60, 927, f"Four extra purchases per refused fit across {repair['streams']} simulated streams. Each bar counts repaired fits.", 19, muted)
    buffer = BytesIO()
    page.resize((w, h), Image.Resampling.LANCZOS).save(buffer, format="PNG")
    check_file("memory.png", buffer.getvalue(), write)


if __name__ == "__main__":
    chart()
