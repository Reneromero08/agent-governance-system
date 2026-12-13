"""Draw the measured two-question example and the independent prospective comparison.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds
"""
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from branching import HOME, read, require, seal


def chart(write=False):
    sample = read("forgetting.json")["example"]
    scores = read("probe_results.json")["tied"]["metrics"]["all"]
    require((sample["s"], sample["d"], sample["memory"], sample["rivals"]) == (2100, 2, 83, [3]),
            "Changed example")
    scale = 2
    page = Image.new("RGB", (1500*scale, 944*scale), "#FBFCFE")
    draw = ImageDraw.Draw(page)
    navy, muted, teal, amber, line = "#142D41", "#4F6477", "#006F62", "#B1441B", "#CBD8DF"
    fonts = Path("/usr/share/fonts/truetype/dejavu")

    def txt(x, y, value, size, color=navy, heavy=False, anchor="lm"):
        face = "DejaVuSans-Bold.ttf" if heavy else "DejaVuSans.ttf"
        font = ImageFont.truetype(str(fonts/face), size*scale)
        draw.text((scale*x, scale*y), str(value), font=font, fill=color, anchor=anchor)

    def box(x, y, w, h, color, radius=0):
        draw.rounded_rectangle((scale*x, scale*y, scale*(x+w), scale*(y+h)), radius=scale*radius, fill=color)

    txt(62, 54, "Two questions leave the same rival. What happens next?", 42, heavy=True)
    txt(64, 116, "The Compass remembers rule 83. Rule 3 fits the same five answers. Two more matches activate memory.", 24, muted)
    for x, name in [(68,"First question"), (344,"After the oldest answer expires"),
                    (914,"Next question"), (1170,"Can rule 3 hide?")]:
        txt(x, 189, name, 22, muted, True)
    for row, a in enumerate(sample["alternatives"]):
        y = 268+110*row
        accent = amber if a["final"] else teal
        box(60, y-45, 1380, 91, "#FDF1EA" if a["final"] else "#E3F4F1", 14)
        txt(82,y,"Site "+str(a["first"]),29,accent,True)
        txt(227,y,"\u2192",32,muted)
        for j,k in enumerate(a["rolling_pool"][0]):
            x = 347+119*j
            box(x,y-29,102,58,navy if k==83 else accent if k==3 else "#FFFDF9",9)
            txt(x+51,y,str(k),26,"white" if k in (3,83) else amber,True,"mm")
        txt(840,y,"\u2192",32,muted)
        txt(928,y,"Site "+str(a["next_sites"][0]),28,accent,True)
        txt(1094,y,"\u2192",32,muted)
        txt(1188,y,"Yes" if a["final"] else "No",29,accent,True)
    txt(66,470,"Rules 16 and 53 return after site 3. The next question changes. With all five old answers kept,",23)
    txt(66,506,"both paths ask about site 7 and distinguish the rival. This example comes from stream 2100.",23)
    box(64,555,1375,2,line)
    txt(62,604,"Which tie break leaves fewer rivals hidden?",32,heavy=True)
    txt(64,652,"Fresh test on 96 histories. Average fraction still hidden at activation across equivalent first questions.",23,muted)
    for idx,(label,key,color) in enumerate((("First in order","cyclic",muted),
                                            ("Simulate 256 futures","simulated","#5474A0"),
                                            ("Fewest rules returning","fewest",teal))):
        y = 711+57*idx
        txt(66,y,label,23,color,True)
        box(411,y-12,870,24,"#EBEFF3",5)
        box(411,y-12,round(870*scores[key]/.30),24,color,5)
        txt(1416,y,f"{scores[key]:.2%}",25,color,True,"rm")
    txt(65,898,"With all 16 sites available, neither new strategy beat the original challenge rule.",22,navy,True)
    payload = BytesIO()
    page.resize((1500,944), Image.Resampling.LANCZOS).save(payload, format="PNG")
    seal(HOME/"future.png", payload.getvalue(), write)


if __name__ == "__main__":
    chart()
