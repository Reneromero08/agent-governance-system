#!/usr/bin/env python3
# /// script
# dependencies = ["reportlab==5.2.0"]
# ///
"""Build the illustrated Canon edition of The Knowability Engine, 22 December 2026.

FRAME: readout
OFF-FRAME: editorial rendering of archived observations and proposed tests
CARRIER: catalytic_tape
REPRO: python3 -B build_knowability_engine.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, evidence for observation and instrument invention
BRANCH_STATUS: OPEN
OFF_MOONSHOT: retrospective illustration, no new measurements or promotion
Research-Gate: diagnostic report maintenance only.

Use ReportLab 5.2.0 and the DejaVu and Liberation TrueType fonts on Linux.
Run from any directory. Pass --output PATH to write a separate copy.
The prose and drawings live here. The reader's vault is a link destination,
never an input or a build target. The original links require the local mounts.
The default output sits beside this script.
"""

import json
import os
import re
from argparse import ArgumentParser
from io import BytesIO
from itertools import product
from math import atan2, cos, pi, prod, sin
from pathlib import Path

from reportlab.lib.colors import Color, HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
OUT = HERE / "The_Knowability_Engine.pdf"
# Preserve original file links even if the source is checked out elsewhere.
LAB = Path("/run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/THOUGHT/LAB")
VAULT = Path("/home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon")
SOURCES = {
    "design": "CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/CATOS_KNOWABILITY_RUNTIME_DESIGN.md",
    "neon": "CAT_CAS/active/birth_of_a_compass/neon_compass_aids/README.md",
    "ckr_card": "_refactor/handoffs/NEON-20261222231600.md",
    "wave_card": "_refactor/handoffs/NEON-20261222221800.md",
    "latent": "_refactor/handoffs/NEON-20261222223720.md",
    "reports": "CAT_CAS/active/birth_of_a_compass/knowability_reports/README.md",
    "geometry": "CAT_CAS/active/birth_of_a_compass/knowability_reports/Geometry_of_Knowability.pdf",
    "kauri": "CAT_CAS/active/birth_of_a_compass/knowability_reports/kauri.md",
    "maple": "CAT_CAS/active/birth_of_a_compass/knowability_reports/maple.md",
    "primon_summary": "CAT_CAS/active/birth_of_a_compass/knowability_reports/primon_synthesis/README.md",
    "primon": "CAT_CAS/active/birth_of_a_compass/knowability_reports/primon_synthesis/output/pdf/PRIMON.pdf",
    "spatial": "CAT_CAS/active/birth_of_a_compass/automorphic_instruments/spatial_level/REPORT.md",
    "survival": "CAT_CAS/active/birth_of_a_compass/new_measurements/SURVIVAL.md",
    "survival_card": "_refactor/handoffs/KBQA-20261222230839.md",
    "walls": "CAT_CAS/THREE_WALLS_INDEX.md",
    "ledger": "CAT_CAS/active/c_wall_2_multitape/moonshot_core/TREE_LEDGER.md",
}
CANON = [
    ("\u2665 \u2665 What Is My System - FINAL.md", "What Is My System \u2014 The Final Synthesis"),
    ("Catalysis/\u2665 \u2665 Catalysis Is The Hologram.md", "Catalysis Is the Hologram"),
    ("The Geometry of Knowability.md", "The Geometry of Knowability"),
    ("\u2665 THE_WALL.md", "The Wall"),
    ("The Final Polytope.md", "The Final Polytope"),
    ("\u2665 Holo Format.md", "Holo Format"),
    ("Catalysis/\u2665 \u2665 \u2665 The Catalytic Singularity.md", "The Catalytic Singularity"),
    (
        "Catalysis/\u2665 Topological Sensors of Catalytic Boundaries.md",
        "Topological Sensors of Catalytic Boundaries",
    ),
    ("Catalysis/\u2665 Catalytic Boundary Cosmology.md", "Catalytic Boundary Cosmology"),
    ("\u2665 ENTROPY.md", "Entropy"),
]


def render():
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the evidence checks.")
    d = HERE
    k = d.parent / "neon_compass_aids/neo_catalytic_bridge"
    au = d.parent / "automorphic_instruments"
    m = VAULT / "The Knowability Engine.md"
    links = {name: LAB / suffix for name, suffix in SOURCES.items()}
    canon = [(VAULT / suffix, label) for suffix, label in CANON]
    pg = 0
    pdf = BytesIO()
    ext = [
        "https://eccc.weizmann.ac.il/report/2023/174/",
        "https://arxiv.org/abs/2602.14320",
        "https://arxiv.org/abs/2604.02606v2",
        "https://www.cs.princeton.edu/courses/archive/fall06/cos576/papers/bennett73.html",
        "https://www.nature.com/articles/nature10872",
    ]
    for n, filename in zip(
        ["R", "B", "I", "S", "D", "M", "K"],
        [
            "liberation/LiberationSerif-Regular",
            "liberation/LiberationSerif-Bold",
            "liberation/LiberationSerif-Italic",
            "dejavu/DejaVuSans",
            "dejavu/DejaVuSans-Bold",
            "dejavu/DejaVuSansMono",
            "dejavu/DejaVuSansMono-Bold",
        ],
    ):
        fm.registerFont(TTFont(n, "/usr/share/fonts/truetype/" + filename + ".ttf"))
    W, H = 640, 850
    # Use the first edition's publication timestamp on every rebuild.
    previous_epoch = os.environ.get("SOURCE_DATE_EPOCH")
    os.environ["SOURCE_DATE_EPOCH"] = "1797985135"
    try:
        C = Canvas(pdf, pagesize=(W, H), pageCompression=1, initialFontName="S", lang="en-US")
    finally:
        if previous_epoch is None:
            os.environ.pop("SOURCE_DATE_EPOCH")
        else:
            os.environ["SOURCE_DATE_EPOCH"] = previous_epoch
    C.setDateFormatter(lambda *_: "D:20261222171855-07'00'")
    C.setTitle("The Knowability Engine")
    C.setAuthor("CAT_CAS  /  AGS Lab")
    C.setSubject(
        "An illustrated edition of the Canon manuscript, 22 December 2026. Observation, instrument invention, catalytic restoration and evidence."
    )
    C.setCreator("CAT_CAS  /  Canon \u2022 Illustrated edition")
    C.setKeywords("Compass, CatOS, CKR, AGS, Primon, NEO, catalytic epistemology")
    C.setViewerPreference("DisplayDocTitle", "true")
    ink = "#102C3C"
    dark = "#092331"
    deep = "#051B29"
    teal = "#006D69"
    mint = "#5DE1C1"
    orange = "#B33C1E"
    peach = "#FF9261"
    paper = "#FAF9F4"
    slate = "#395567"
    light = "#B6CDD0"
    pale = "#E2F1EB"
    fog = "#E7ECEB"
    grid = "#B6CACA"
    white = "#FFFFFF"
    cream = "#FFF0E4"
    L = 48
    R = 592
    A = 544

    def color(c):
        return HexColor(c) if isinstance(c, str) else c

    def blend(a, b, t):
        a = color(a)
        b = color(b)
        return Color(*(u + (v - u) * t for u, v in zip(a.rgb(), b.rgb())))

    def rect(x, y, w, h, c):
        C.setFillColor(color(c))
        C.rect(x, H - y - h, w, h, fill=1, stroke=0)

    def line(x, y, u, v, c=grid, w=0.75):
        C.setStrokeColor(color(c))
        C.setLineWidth(w)
        C.line(x, H - y, u, H - v)

    def dot(x, y, r, c, s=None, w=1):
        C.setFillColor(color(c))
        C.setStrokeColor(color(s or c))
        C.setLineWidth(w)
        C.circle(x, H - y, r, stroke=int(s != None), fill=1)

    def path(pts, c, w=1, fill=None):
        p = C.beginPath()
        p.moveTo(pts[0][0], H - pts[0][1])
        for x, y in pts[1:]:
            p.lineTo(x, H - y)
        if fill:
            p.close()
            C.setFillColor(color(fill))
        C.setStrokeColor(color(c))
        C.setLineWidth(w)
        C.drawPath(p, stroke=1, fill=int(fill != None))

    def arrow(x, y, u, v, c=teal, w=1.2):
        a = atan2(v - y, u - x)
        line(x, y, u, v, c, w)
        path(
            [
                (u - 6 * cos(a + 0.46), v - 6 * sin(a + 0.46)),
                (u, v),
                (u - 6 * cos(a - 0.46), v - 6 * sin(a - 0.46)),
            ],
            c,
            w,
        )

    def arc(x, y, u, v, c=teal, w=1):
        C.setLineWidth(w)
        C.setStrokeColor(color(c))
        C.bezier(x, H - y, x + (u - x) * 0.51, H - y, x + (u - x) * 0.49, H - v, u, H - v)

    def goto(target, x, y, w, h):
        box = (x, H - y - h, x + w, H - y)
        if type(target) == int:
            C.linkRect("", f"p{target}", box, relative=0, thickness=0)
        else:
            if isinstance(target, Path):
                if target.is_relative_to(HERE.parents[3]):
                    target = LAB / target.relative_to(HERE.parents[3])
                target = target.as_uri()
            C.linkURL(target, box, relative=0, thickness=0)

    def width(t, f, z):
        return fm.stringWidth(str(t), f, z)

    checks = []

    def tx(x, y, t, f="S", z=11.2, c=ink, al="l", mx=None, link=None):
        t = str(t)
        w = width(t, f, z)
        if mx and w > mx + 0.1:
            raise ValueError("wide", pg, round(w, 1), mx, t)
        x -= w * {"l": 0, "r": 1, "c": 0.5}[al]
        if x < 1 or x + w > 639:
            raise ValueError("offpage", pg, x, x + w, t)
        for ch in t:
            if ord(ch) not in fm.getFont(f).face.charToGlyph:
                raise ValueError("MISSING", pg, f, ch)
        C.setFillColor(color(c))
        C.setFont(f, z)
        C.drawString(x, H - y, t)
        if link:
            goto(link, x, y - z, w, z * 1.32)
        checks.append([pg, x, y - z * 0.74, x + w, y + z * 0.16, t])

    def wrap(t, f, z, w):
        le = []
        for v in t.split():
            if not le or width(le[-1] + " " + v, f, z) > w:
                le.append(v)
            else:
                le[-1] += " " + v
        return le

    def para(y, t, x=L, w=A, *, f="S", z=11.3, ld=16.8, c=ink, end=None):
        for a1 in wrap(t, f, z, w):
            tx(x, y, a1, f, z, c, mx=w)
            y += ld
        if end and y - ld > end:
            raise ValueError("too long", pg, t[:20], y - ld, end)
        return y

    def cap(y, t, x=L, w=A, **kw):
        return para(y, t, x, w, z=9.65, ld=14.1, c=slate, **kw)

    def lab(x, y, t, c=teal, mx=None):
        tx(x, y, t, "K", 9.5, c, mx=mx)

    def sub(y, t, x=L, mx=A):
        tx(x, y, t, "B", 19, ink, mx=mx)

    def ttl(y, t, z=33):
        z = min(z, A / width(t, "R", 1))
        tx(L, y, t, "R", z, ink)

    def big(y, t, z=19, fg=teal, bg=pale):
        rect(L, y, A, 51, bg)
        tx(320, y + 32, t, "S", z, fg, "c", 515)

    def figure(y, n, t):
        lab(L, y, f"FIG. {n:02d}")
        tx(110, y, t, "D", 10.2, ink, mx=482)

    def note(y, name, t):
        rect(L, y, A, 775 - y, dark)
        lab(64, y + 21, name, mint)
        para(y + 42, t, 64, 512, z=10.6, ld=15.35, c=white, end=762)

    def openpage(n, title, section=None, lead=None, foot="", dest=19):
        nonlocal pg
        pg = n
        if n > 1:
            C.showPage()
        C.bookmarkPage("p" + str(n))
        C.addOutlineEntry(title, "p" + str(n))
        rect(0, 0, W, H, paper)
        if section:
            tx(L, 35, "THE KNOWABILITY ENGINE    /    " + section, "K", 9, teal, mx=403)
            tx(R, 35, "CAT_CAS   /   22 DEC 2026", "M", 8.85, slate, "r")
            line(L, 48, R, 48, ink, 1)
            ttl(98, title)
            para(126, lead, f="R", z=15.3, ld=19.2, c=slate, end=166)
            line(L, 802, R, 802, ink, 1)
            tx(L, 824, "CONTENTS", "K", 8.7, teal, link=2)
            tx(109, 824, "/", "M", 8.7, slate)
            tx(126, 824, foot, "M", 8.3, slate, mx=398, link=dest)
            tx(R, 824, f"{n:02d} / 20", "K", 9, ink, "r")

    def table(y, headers, rows, xs, h=32, colors=None, hi=(), z=10.55):
        rect(L, y, A, 26, ink)
        for t, x in zip(headers, xs):
            tx(x, y + 17, t, "K", 9.1, white)
        y += 26
        for i, row in enumerate(rows):
            if i in hi:
                rect(L, y, A, h, pale)
            for j, (t, x) in enumerate(zip(row, xs)):
                tx(
                    x,
                    y + h / 2 + 3.8,
                    t,
                    "D" if j == 0 else "S",
                    z,
                    colors[j] if colors else ink,
                    mx=(xs + [R + 3])[j + 1] - x - 9,
                )
            y += h
            line(L, y, R, y)
        return y

    def iris(cx, cy, rad, n=94):
        # Nested phase trajectories, drawn in vector form.
        for i in range(1, 6):
            dot(cx, cy, rad * i / 5, deep)
        for j in range(1, 7):
            C.setLineWidth(0.47)
            C.setStrokeColor(color("#234351"))
            C.circle(cx, H - cy, rad * j / 6, stroke=1, fill=0)
        for i in range(96):
            a = 2 * pi * i / 96
            b = 1.026 if i % 4 else 1.06
            line(
                cx + rad * cos(a),
                cy + rad * sin(a),
                cx + rad * b * cos(a),
                cy + rad * b * sin(a),
                light if i % 12 == 0 else slate,
                0.62,
            )
        for j in range(n):
            t = j / (n - 1)
            a = t * pi
            s = 0.21 + 0.28 * (sin(2 * a)) ** 2
            pts = []
            for i in range(161):
                b = 2 * pi * i / 160
                x = cos(b) * (0.94 - 0.13 * sin(a * 2) ** 2)
                y = s * sin(b)
                pts.append(
                    (cx + rad * (x * cos(a) - y * sin(a)), cy + rad * (y * cos(a) + x * sin(a)))
                )
            path(pts, blend("#216679", mint, 0.5 + 0.5 * cos(2 * a + 0.6)), 0.52)
        for j in range(17):
            a = pi / 4 + pi * j / 32
            pts = []
            for i in range(181):
                b = 2 * pi * i / 180
                x = 0.84 * cos(b)
                y = (0.19 + 0.005 * j) * sin(b)
                pts.append(
                    (cx + rad * (x * cos(a) - y * sin(a)), cy + rad * (y * cos(a) + x * sin(a)))
                )
            path(pts, blend("#AB5843", "#FFBD83", j / 16), 0.7)
        dot(cx, cy, 0.148 * rad, deep, mint, 0.7)
        for i in range(8):
            a = i * pi / 4
            dot(
                cx + 0.113 * rad * cos(a),
                cy + 0.113 * rad * sin(a),
                0.012 * rad,
                peach if i in (1, 5) else mint,
            )
        dot(cx, cy, rad * 0.027, white)

    openpage(1, "The Knowability Engine")
    rect(0, 0, W, H, deep)
    tx(L, 39, "AGS LAB    /    CAT_CAS    /    CANON", "K", 10.3, mint)
    tx(R, 39, "ILLUSTRATED EDITION    01 / 20", "M", 9.5, light, "r")
    line(L, 56, R, 56, "#649298")
    tx(45, 127, "The Knowability Engine", "R", 54, white, mx=555)
    tx(L, 162, "Observation, invention and the cost of knowing", "R", 23.5, mint)
    iris(320, 411, 201)
    for i, t in enumerate(["OBSERVE", "RESTORE"]):
        tx([48, 592][i], 414, t, "K", 9.6, light, ["l", "r"][i])
    line(L, 657, R, 657, "#649298")
    tx(L, 700, "Which worlds survive what I have measured?", "R", 25.8, white)
    tx(L, 734, "What can I safely do while they still disagree?", "R", 25.8, white)
    tx(L, 804, "CATALYTIC EPISTEMOLOGY    /    22 DEC 2026", "K", 9.5, mint)
    tx(R, 804, "CONTENTS   \u2192", "K", 10, mint, "r", link=2)
    openpage(
        2,
        "What would it take to know?",
        "OVERVIEW",
        "Two observers can agree on what to do and disagree about what they saw. A machine that knows the difference can spend its next measurement where it matters.",
        "Canon manuscript   /   The Knowability Engine",
        m,
    )
    lab(L, 193, "THE ENGINE IN ONE SENTENCE")
    para(
        222,
        "The Knowability Engine is a proposed catalytic system that tracks which worlds remain possible, builds a test when it needs one, restores what it borrows and gives an auditable reason to act or abstain.",
        f="R",
        z=19.6,
        ld=24,
        end=296,
    )
    line(L, 319, R, 319)
    lab(L, 346, "READING PATH")
    tx(R, 346, "SELECT A SECTION", "M", 9, slate, "r")
    for i, (p, title, desc) in enumerate(
        [
            (3, "What survives a reading", "Projection, shared action and calibration"),
            (6, "What must come back", "Catalytic memory and the four layers"),
            (8, "What the tests found", "Compass, the survival study and Primon"),
            (12, "What ran on the GPU", "CatOS, memory order and NEO"),
            (14, "What remains a design", "CKR, its decisions and seven tests"),
            (17, "What would count as proof", "Causal controls and the five C-Walls"),
            (19, "Where to check the record", "Linked evidence, Canon and closing statement"),
        ]
    ):
        y = 377 + 41 * i
        tx(L, y, f"{p:02d}", "K", 12, teal)
        tx(85, y, title, "B", 14.6, ink, mx=202)
        tx(292, y, desc, "S", 10.35, slate, mx=284)
        tx(R, y, "\u2192", "S", 12, teal, "r")
        line(L, y + 14, R, y + 14)
        goto(p, L, y - 20, A, 36)
    note(
        677,
        "STATUS AT THE MANUSCRIPT DATE",
        "CatOS ran on a local GPU. Compass found useful measurements and lost two demanding comparisons. The proposed CatOS Knowability Runtime (CKR) still needs an end-to-end test. All five C-Walls remain open in the Lab ledger.",
    )

    openpage(
        3,
        "Two addresses, one reading",
        "01    /    OBSERVATION",
        "Multiply the active switches among 2, 3, 5 and 7 to get an address. The meter reports a ratio after a flip but loses the direction of change.",
        "Geometry of Knowability   /   p. 3",
        d / "Geometry_of_Knowability.pdf",
    )
    figure(192, 1, "The sixteen corners of a four-dimensional cube")
    rect(L, 211, 285, 258, ink)
    pts = {}
    for i in range(16):
        s = 1 if i < 8 else 0.46
        x = 191 + s * (104 * (2 * (i & 1) - 1) + 19 * (2 * ((i >> 2) & 1) - 1))
        y = 340 + s * (71 * (2 * ((i >> 1) & 1) - 1) - 39 * (2 * ((i >> 2) & 1) - 1))
        pts[i] = x, y, prod(p for j, p in enumerate([2, 3, 5, 7]) if i >> j & 1)
    for i, (x, y, v) in pts.items():
        for j in (1, 2, 4, 8):
            if i & j:
                line(x, y, *pts[i ^ j][:2], "#809CA6" if j == 8 else "#ABC9CC", 0.9)
    for i, (x, y, v) in pts.items():
        dot(x, y, 11.8, peach if v in (6, 35) else dark, peach if v in (6, 35) else mint, 0.9)
        tx(x, y + 3.5, v, "K", 10, deep if v in (6, 35) else white, "c")
    lab(357, 224, "COMPLEMENTARY ADDRESSES")
    for i, v in enumerate([1, 2, 3, 5, 6, 7, 10, 14]):
        y = 252 + i * 27.8
        if v == 6:
            rect(355, y - 17, 237, 24, cream)
        for x, t in [(390, v), (474, "\u2194"), (550, 210 // v)]:
            tx(x, y, t, "S", 13, orange if v == 6 else teal, "c")
    cap(
        491,
        "Each edge flips one switch. The meter divides the larger address by the smaller. Start each comparison from the restored address. Opposite corners multiply to 210.",
        end=511,
    )
    sub(553, "What the meter throws away")
    para(
        578,
        "Flip switch 2. The address 6 falls to 3. Its opposite, 35, rises to 70. The meter reports 2 both times. In general, complementing all switches sends each address x to 210/x. That reverses every ratio and leaves its unsigned reading unchanged.",
        end=632,
    )
    para(
        657,
        "A strategy that chooses the next flip from past readings gets the same history from either start. It will keep choosing the same moves.",
        end=680,
    )
    note(
        701,
        "THE BOUNDARY",
        "One extra reading that preserves direction separates this pair. A longer sequence of the same unsigned comparisons cannot.",
    )
    openpage(
        4,
        "When is an answer justified?",
        "01    /    SURVIVING WORLDS",
        "Call the state x, the recorded experiment T and the question Q. For a deterministic experiment, an exact answer exists on every possible record precisely when this implication holds.",
        "Geometry of Knowability   /   pp. 5, 11",
        d / "Geometry_of_Knowability.pdf",
    )
    big(182, "T(x) = T(y)    \u21d2    Q(x) = Q(y)")
    para(
        261,
        "If two worlds give the same record and disagree on Q, any single answer fails in one of them. Conversely, if every compatible world gives the same answer, assign that answer to the record. This proves existence. Finding it may still be expensive.",
        end=313,
    )
    sub(349, "The observer belongs in the world")
    para(
        374,
        "Include wiring, calibration and even the meaning of a label in the description. Two observers may read the same display under different conventions \u03b8 and \u03c6.",
        end=410,
    )
    big(429, "T(x, \u03b8) = T(y, \u03c6)    \u21d2    Q(x, \u03b8) = Q(y, \u03c6)", 16.4)
    figure(515, 2, "An action can survive a disagreement about names")
    table(
        530,
        ["POSSIBLE WORLD", "MEANING OF \u201cUP\u201d", "ACCEPTABLE MOVES"],
        [("Wiring A", "North", "North or wait"), ("Wiring B", "South", "South or wait")],
        [60, 213, 400],
        30,
    )
    para(
        646,
        "Let C(y) contain all worlds compatible with record y. An action is safe across them if it belongs to every acceptable set A(w). In this example only waiting survives.",
        end=681,
    )
    big(705, "C(y) \u2260 \u2205       and       \u22c2  A(w) \u2260 \u2205", 17)
    tx(
        320,
        774,
        "The intersection runs over w in C(y). An empty set of worlds calls for a conflict check.",
        "S",
        9.7,
        slate,
        "c",
        544,
    )
    openpage(
        5,
        "The value of a second reading",
        "01    /    CALIBRATION",
        "A sensor reports a bit. A second instrument tells you whether the sensor has reversed its labels. Both readings can be individually useless and jointly decisive.",
        "Geometry of Knowability   /   p. 12",
        d / "Geometry_of_Knowability.pdf",
    )
    figure(183, 3, "Four equally likely worlds, with an independent fair reversal bit")
    rect(L, 203, A, 212, dark)
    for x, t in [
        (106, "TARGET  X"),
        (240, "REVERSAL  C"),
        (397, "READING  Y"),
        (534, "X  RECOVERED"),
    ]:
        tx(x, 230, t, "K", 9.8, mint, "c")
    for i, (x, b) in enumerate(product([0, 1], repeat=2)):
        y = 261 + i * 41
        for mid in [174, 319, 465]:
            line(mid - 43, y, mid - 20, y, slate)
            line(mid + 20, y, mid + 43, y, slate)
        for j, (xx, val) in enumerate(zip([106, 240, 397, 534], [x, b, x ^ b, x])):
            dot(xx, y, 13, [mint, peach][val] if j in (0, 3) else dark, [mint, peach][val], 1.1)
            tx(xx, y + 4, val, "K", 12, deep if j in (0, 3) else [mint, peach][val], "c")
        tx(174, y + 4, "\u2295", "S", 14, white, "c")
        tx(319, y + 4, "=", "S", 13, white, "c")
        tx(465, y + 3, "\u2295 C", "S", 10.2, white, "c")
    cap(
        438,
        "XOR (\u2295) flips a bit when its other input is 1. The meter reports Y = X \u2295 C. Applying the same reversal again gives X = Y \u2295 C.",
        end=456,
    )
    big(480, "I(X ; Y) = I(X ; C) = 0          I(X ; Y, C) = 1 bit", 16.1)
    sub(570, "How would a learner find the calibration page?")
    para(
        597,
        "A filter that drops pages with zero direct gain loses the key. Yet a serial number on the reading can identify the manual without giving away the answer. This is structural addressability. Score what the pair resolves together.",
        end=652,
    )
    note(
        681,
        "WHAT TO TEST",
        "Remove the role labels, keep the structural clue and change the device. Can the learner find the right manual on its own? Compare it with a direct lookup using the same evidence and budget.",
    )
    openpage(
        6,
        "Borrow a bit and give it back",
        "02    /    CATALYSIS",
        "An occupied bit can help compute an answer even when its original value is unknown. The obligation is exact. Every allowed initial value must come back unchanged.",
        "Catalytic contract   /   Canon and reversibility sources",
        20,
    )
    big(184, "(x, w(initial), \u03c4)    \u21a6    (x, w(final), \u03c4)", 17)
    cap(
        256,
        "Here x is the input, w the owned workspace and \u03c4 the borrowed state. Returning \u03c4 alone does not establish that the transformation of w is reversible.",
        end=275,
    )
    figure(312, 4, "A reversible example with one dirty bit and one output bit")
    for y, t in [(366, "Input"), (417, "Borrowed"), (468, "Output")]:
        tx(L, y + 4, t, "D", 10.3, ink)
        line(142, y, 570, y, grid)
    for j, (x, label, vals) in enumerate(
        [
            (156, "START", ["x", "\u03c4", "y"]),
            (286, "ADD TO OUTPUT", ["x", "\u03c4", "y \u2295 \u03c4"]),
            (414, "FLIP BY INPUT", ["x", "\u03c4 \u2295 x", "y \u2295 \u03c4"]),
            (548, "WORK + UNDO", ["x", "\u03c4", "y \u2295 x"]),
        ]
    ):
        tx(x, 338, label, "K", 8.55, teal, "c")
        for i, v in enumerate(vals):
            y = 366 + 51 * i
            rect(x - 42, y - 16, 84, 32, pale if (j == 3 and i > 0) else fog)
            tx(x, y + 4.5, v, "S", 12.5, teal if j == 3 else ink, "c")
            if j < 3:
                arrow(x + 44, y, x + 84, y, slate, 0.85)
    para(
        517,
        "First XOR the borrowed bit into the output. Flip the borrowed bit by x. XOR its new value into the output, then undo the flip. The two copies of \u03c4 cancel. Starting with y = 0 leaves a copy of x in the output and \u03c4 intact.",
        end=571,
    )
    sub(609, "What restoration costs")
    para(
        635,
        "An unknown \u03c4 masks v in \u03c4 \u2295 v. Recovering v from that bit alone is impossible. Charge snapshots, archives and instrument banks to owned storage (S_owned). Track occupied space borrowed temporarily as W_cat.",
        end=686,
    )
    note(
        700,
        "THE THERMAL LIMIT",
        "Reversible logic can avoid erasure. The machine still consumes power. This example shows exact restoration, with no claim that it saves gates over a direct XOR.",
    )
    openpage(
        7,
        "One question across four layers",
        "02    /    ARCHITECTURE",
        "What distinction survives the measurement, what would resolve the rest, and how can someone check the answer? The four layers divide those responsibilities.",
        "System design   /   Canon and CKR v1",
        k / "CATOS_KNOWABILITY_RUNTIME_DESIGN.md",
    )
    figure(182, 5, "How a proposed measurement moves through the system")
    for i, (label, a1, a2) in enumerate(
        [
            ("COMPASS", "List the surviving worlds", "Find two explanations that still disagree."),
            ("INSTRUMENT", "Design the next test", "Calibrate it and try it on withheld cases."),
            (
                "CATOS  /  CKR",
                "Run the comparison",
                "Borrow memory, read the result and restore state.",
            ),
            ("AGS", "Check the record", "Review cost, controls, evidence and the decision."),
        ]
    ):
        y = 211 + i * 77
        dot(65, y + 21, 16, ink if i != 3 else teal)
        tx(65, y + 25, i + 1, "K", 11, white, "c")
        if i < 3:
            arrow(65, y + 39, 65, y + 79, teal)
        lab(97, y + 25, label)
        tx(204, y + 14, a1, "B", 16.8, ink)
        tx(204, y + 36, a2, "S", 10.5, slate, mx=348)
        line(97, y + 57, R, y + 57)
    cap(
        522,
        "AGS sets the contract before a run and audits it afterward. CatOS is the working substrate. CKR specifies how a learned instrument would run there.",
        end=541,
    )
    sub(577, "Why phase matters to the Canon")
    para(
        604,
        "Two complex signals a and b can have fixed magnitudes and still reinforce or cancel each other. A joint measurement can expose the relation their separate intensities lose.",
        end=642,
    )
    big(658, "|a + b|\xb2 = |a|\xb2 + |b|\xb2 + 2 Re(a b*)", 17)
    cap(
        734,
        "Here b* is the complex conjugate of b. The final term depends on relative phase. The Canon treats that relation as a model for meaning between signs, and uses topology to ask what survives a closed traversal.",
        end=769,
    )

    def read(p):
        return json.loads(p.read_text())

    wa = k / "wave60a_all_lanes_cpu_results.json"
    wb = k / "wave60b_multihop_multitenant_neo_results.json"
    oracle = read(wa)["part1_compass_nonprecompilable_signed_oracle"]["benchmarks"]
    aud = read(wa)["part2_catos_v33_independent_audit"]
    assert [v["adaptive_ok"] for v in oracle] == [256] * 6
    assert [v["uncal_adaptive_ok"] for v in oracle] == [123, 137, 118, 148, 132, 128]

    def scores(name):
        return [
            [int(r[s]["value"]) for s in ("candidate", "baseline")]
            for r in read(d / (name + "_pairs.json"))["rows"].values()
        ]

    assert scores("kauri") == [[96, 101], [199, 203]]
    assert scores("maple") == [[208, 223], [155, 251]]
    openpage(
        8,
        "Who designed the question?",
        "03    /    COMPASS",
        "An instrument is a strategy for choosing a measurement. A strong result with a supplied strategy and a successful search for a new one answer different questions.",
        "Wave 60A.1   /   Kauri, gate 083",
    )
    sub(190, "A calibrated route through a tree")
    para(
        216,
        "In Wave 60A, the designers supplied a routing rule and supervised calibration. At each branch, a reading told the observer where to look next. The calibrated strategy solved all 256 cases in each of six synthetic test settings.",
        end=268,
    )
    figure(302, 6, "Correct decisions out of 256 in each setting")
    for x, t in [(L, "TREE DEPTH"), (190, "FAMILY 0"), (330, "FAMILY 1"), (470, "FAMILY 2")]:
        lab(x, 333, t)
    for i in range(2):
        y = 359 + i * 64
        tx(L, y + 15, str(i + 4), "R", 25, ink)
        for j in range(3):
            x = 190 + 140 * j
            v = oracle[i * 3 + j]
            for a1, (label, c1) in enumerate(
                [("adaptive_ok", teal), ("uncal_adaptive_ok", orange)]
            ):
                val = v[label]
                rect(x, y - 5 + a1 * 19, 86, 10, fog)
                rect(x, y - 5 + a1 * 19, 86 * val / 256, 10, c1)
                tx(x + 95, y + 4 + a1 * 19, val, "K", 10, c1)
    for i, (t, col) in enumerate([("With calibration", teal), ("Without calibration", orange)]):
        x = 190 + 162 * i
        rect(x, 469, 9, 9, col)
        tx(x + 16, 478, t, "S", 9.65, slate)
    line(L, 498, R, 498)
    sub(533, "Kauri asked whether earlier inventions mattered")
    para(
        559,
        "In gate 083 a sender answered sixteen binary questions about a hidden word. Across four galleries, 507 distinct reply histories led to only 366 distinct guesses. The receiver lost distinctions the questions had already preserved.",
        end=611,
    )
    table(
        629,
        ["BANK", "COMPASS", "BEST COMPARISON", "GAP"],
        [("MPNet", "96 / 256", "101 / 256", "\u22125"), ("Multi-QA", "199 / 256", "203 / 256", "\u22124")],
        [59, 202, 328, 522],
        28,
        [ink, ink, teal, orange],
    )
    cap(
        740,
        "Shuffling the outputs of earlier instruments left the same winning program and the same decisions. It called no parent. Zero cases established that prior inventions were necessary.",
        end=774,
    )
    openpage(
        9,
        "The right pair, the wrong cutoff",
        "03    /    COMPASS",
        "Maple found the two necessary measurements among eight. Both alone carried zero information about whether two words matched. Together they gave a useful ranking.",
        "Maple   /   gate 084   /   scored decisions",
        d / "maple.md",
    )
    figure(184, 7, "First held-out Multi-QA bundle, with scores multiplied by 1,000")
    x0 = 137
    length = 424
    scale = lambda t: x0 + length * t / 2
    for j in range(5):
        x = scale(j / 2)
        line(x, 229, x, 382, grid, 0.6)
        tx(x, 401, f"{j / 2:g}", "M", 9.5, slate, "c")
    for j, (name, val) in enumerate(
        [("A / A", 1.464), ("B / B", 0.659), ("A / B", 0.603), ("B / A", 0.084)]
    ):
        y = 249 + j * 37
        cc = teal if j < 2 else slate
        tx(57, y + 4, name, "K", 11, cc)
        line(x0, y, scale(val), y, cc, 3)
        dot(scale(val), y, 5, cc)
        tx(scale(val) + 7, y + 4, f"{val:.3f}", "K", 10.3, cc)
    xc = scale(1.671)
    line(xc, 225, xc, 382, orange, 1.5)
    tx(xc, 216, "CUTOFF  1.671", "K", 9.35, orange, "c")
    cap(
        429,
        "Both true matches (teal) outrank both mismatches. All four scores fall below the frozen cutoff, so the rule calls all four mismatches. The displayed values are rounded.",
        end=449,
    )
    sub(488, "A fair comparison uses the same two readings")
    table(
        508,
        ["RULE", "MPNET", "MULTI-QA"],
        [
            ("One reading", "128 / 256", "128 / 256"),
            ("Maple, frozen rule", "208 / 256", "155 / 256"),
            ("Row-centered cosine", "223 / 256", "251 / 256"),
        ],
        [60, 329, 474],
        30,
        hi=(2,),
    )
    para(
        651,
        "On Multi-QA, Maple rejected all 128 mismatches and missed 101 of the 128 matches. Replacing either required input with an independent draw reduced both banks to 128 correct.",
        end=691,
    )
    note(
        699,
        "STOP_LOCAL_TUNING   /   GATES 083 AND 084",
        "Calibration labels and a shared reference order were supplied. A new claim needs fresh transfer without recipient labels and a win over direct comparison.",
    )
    sur = d.parent / "new_measurements"
    rec = read(sur / "survival_receipt.json")
    live = [v["live"] for v in rec["cases"]]
    assert len(live) == 96 and all(w["status"] == "verified" for w in live)
    assert min(w["minimum"] for w in live) == 236352
    assert [sum(w[q] for w in live) for q in ["initial", "charged", "remaining", "pools"]] == [
        3409615738,
        2335971821,
        1073643917,
        346,
    ]
    bills = [
        sum(w["counts"].get(q, 0) for w in live)
        for q in ["work", "pulse", "pad", "control", "send", "life"]
    ]
    assert sum(bills) == 2335971821 and rec["boundary"]["short_margin_deaths"] == 84
    openpage(
        10,
        "Can the observer afford to know?",
        "03    /    COMPASS",
        "Eight observers share hidden supplies. Every reading, message and operating tick draws from the very balance they want to learn. They must pay as they go.",
        "Surviving verification   /   experiment and ledger",
        sur / "SURVIVAL.md",
    )
    figure(185, 8, "A safe question when the possible balances are 100 credits apart")
    rect(L, 205, A, 143, dark)
    tx(68, 232, "POSSIBLE BALANCES", "K", 9, mint)
    tx(68, 264, "73, 173, 273, \u2026", "R", 22, white)
    tx(68, 316, "Ask for 74 credits.", "R", 17, white)
    for i, (title, why) in enumerate(
        [("Refusal", "Exactly 73 remain."), ("Acceptance", "At least 99 remain.")]
    ):
        y = 242 + 63 * i
        arc(230, 275, 335, y, mint if i else peach, 1.3)
        dot(335, y, 3, mint if i else peach)
        tx(350, y - 3, title, "D", 11.4, mint if i else peach)
        tx(350, y + 15, why, "S", 10.8, white)
    cap(
        370,
        "Balances are shown before reply fees. Either outcome can cover a future bill of 72 credits and leave the pool positive. Only accepted jobs consume the requested amount.",
        end=386,
    )
    para(
        418,
        "The meters narrow the balance to r + kM, where 0 \u2264 r < M and k is a nonnegative integer. Request r + 1. Acceptance leaves at least M \u2212 1 \u2265 r before fees. Refusal proves the balance is r. Add prior spending to recover the starting amount.",
        end=471,
    )
    sub(504, "The full ledger across 96 simulated worlds")
    x = L
    for val, col in zip([bills[0], sum(bills[1:]), 1073643917], [ink, orange, teal]):
        w = A * val / 3409615738
        rect(x, 523, w, 18, col)
        x += w
    for i, (name, val, col) in enumerate(
        [
            ("ACCEPTED WORK", bills[0], ink),
            ("OTHER CHARGES", sum(bills[1:]), orange),
            ("LEFT  /  31.49%", 1073643917, teal),
        ]
    ):
        x = L + i * 187
        lab(x, 563, name, col)
        tx(x, 590, f"{val:,}", "R", 20, col)
    cap(
        613,
        "Other charges include 125,805,084 for pulses, 113,408,905 for padding, 11,250,688 for control, 3,040,415 for communication and 360,846 for life. The controller price is a model allowance.",
        end=630,
    )
    para(
        660,
        "All 346 pools survived a check, 64 report ticks and 256 further ticks. They allowed for up to 512 job rounds and prepaid nothing.",
        end=701,
    )
    note(
        703,
        "THE STARTUP LIMIT",
        "All 32 underfunded controls failed. The guarantee begins after discovery, once the worst-case bill fits. It does not promise indefinite operation.",
    )
    # Compare the exact rational certificate before rounding it for print.
    certificate = read(au / "picard_registration/occupied.json")["inclusion"]
    assert certificate["distance"] * 10**21 == 40318893075 * certificate["scale"]
    spatial = au / "spatial_level/checked.json"
    if spatial.is_file():
        result = read(spatial)
        assert (result["announced"], result["fresh"], result["schedule"]) == (6, 7, 11)
        assert result["checked"] == 12 * (3 + 19)
    openpage(
        11,
        "How much can a prefix hide?",
        "03    /    PRIMON",
        "A long sequence of matching coefficients can leave a vast family of arithmetic waves indistinguishable. The answer depends on which rivals the observer admits.",
        "Primon   /   pp. 7, 13\u201316, 19",
        d / "primon_synthesis/output/pdf/PRIMON.pdf",
    )
    figure(182, 9, "The sign choices left by 4,096 matching coefficients")
    for i in range(464):
        x = L + (i % 58) * 9.415
        y = 202 + (i // 58) * 9.4
        rect(x, y, 7.1, 7.1, slate if i < 301 else orange)
    lab(L, 299, "301 INDEPENDENT CONSTRAINTS", slate)
    tx(R, 299, "163 FREE SIGNS", "K", 9.5, orange, "r")
    para(
        331,
        "Of 464 binary choices, 163 remain free after the prefix constraints. This gives 2\xb9\u2076\xb3 rivals in a constructed family of primitive weight-one waves. Each square represents one dimension in a basis adapted to the constraints.",
        end=386,
    )
    sub(419, "What changes when the observer moves?")
    para(
        445,
        "Under a primitive newform assumption, a reflected magnitude measured to \xb10.01% confines the level to [12,450.574, 12,451.426]. Only the integer 12,451 fits. A wider class admits oldforms that can pass the same test.",
        end=499,
    )
    table(
        515,
        ["SPATIAL TEST", "READINGS PER WAVE", "RIVALS REJECTED"],
        [
            ("Three announced points", "3", "6 / 11"),
            ("Fresh triple after commitment", "3", "7 / 11"),
            ("Fresh triple + eight scale changes", "19", "11 / 11"),
        ],
        [59, 303, 465],
        28,
        hi=(2,),
        z=10.1,
    )
    cap(
        650,
        "The original survived. Nineteen counts complex readings. The separate announced control brings the audit to 22 per wave. Finite precision and cancellation in mixtures still matter.",
        end=668,
    )
    note(
        686,
        "SEPARATE SPECTRAL RESULT",
        "Seven odd Picard windows have certificates. The seventh center has a distance bound of 4.0318893075 \xd7 10\u207b\xb9\xb9. The proposed hidden-law test on page 19 of Primon remains unrun at this checkpoint.",
    )
    wave = read(wb)
    one, two, three = [
        next(val for key, val in wave.items() if key.startswith("suite" + str(i)))
        for i in (1, 2, 3)
    ]
    assert not wave["all_passed"] and wave["banned_avx_bmi_insns"] == 0
    assert one["ingest"]["raw_bytes"] == 3699376128 and one["ingest"]["hvm4_bytes"] == 1676279808
    assert one["ingest"]["cold_pages"] == 1008 and one["streamed_tokens"] == 65088
    assert [v["multihop_hit"] for v in one["multihop_chains"]] == [True, True, False]
    assert one["multihop_chains"][2]["multihop_loaded_pages"] == [140, 100, 880]
    assert two["round_robin_recall_hits"] == 8 and two["cross_tenant_isolation_blocked"] == 4
    assert (
        three["kv_28layer_sha256_verified"] == "40/40"
        and three["live_qwen7b_adaptive_total_ok"] == 76
    )
    assert aud["total_frozen_pairs_recomputed"] == 36 and len(aud["new_v33_catches"]) == 3
    openpage(
        12,
        "A long memory can miss a link",
        "04    /    CATOS",
        "CatOS streamed 65,088 tokens through a 1,024-slot key/value cache on an RTX 3060. Could Qwen2.5-7B-Instruct follow a chain of facts across those pages?",
        "Wave 60B   /   suite 1   /   archived GPU result",
        wb,
    )
    figure(181, 10, "The three retrieval chains, with page numbers in reading order")
    rect(L, 201, A, 232, ink)
    for x, t in [(68, "START"), (240, "PAGE 1"), (337, "PAGE 2"), (434, "PAGE 3"), (569, "OUTPUT")]:
        tx(x, 227, t, "K", 9.4, light, "r" if x == 569 else "l" if x == 68 else "c")
    for j, (name, response) in enumerate(
        [("Vega", "Kyoto"), ("Solis", "Quartz"), ("Lyra", "Cedar")]
    ):
        y = 265 + j * 60
        row = one["multihop_chains"][j]
        tx(68, y + 5, name, "B", 16, white)
        for i, (u, v) in enumerate(zip(row["multihop_loaded_pages"], row["true_pages"])):
            x = 240 + 97 * i
            if i:
                arrow(x - 73, y, x - 24, y, light)
            dot(x, y, 19, mint if u == v else peach)
            tx(x, y + 4, u, "K", 11, ink, "c")
        tx(569, y + 5, response, "B", 16, mint if j < 2 else peach, "r")
    tx(337, 421, "needed 520", "K", 9.7, peach, "c")
    cap(
        456,
        "Vega and Solis each needed two hops. On the three-hop Lyra case, page 100 displaced the required bridge page 520. The expected answer was Lisbon. Both one-hop and hot-only controls scored 0/3.",
        end=490,
    )
    sub(529, "What the compression number means")
    para(
        555,
        "CatOS wrote 1,008 cold pages in the HVM4-Q8Q4 .holo format. The archived payload went from 3,699,376,128 to 1,676,279,808 bytes, a 2.207\xd7 size ratio. Streaming took 203.13 seconds. A Layer 18 index used 16 subkeys and dp4a integer dot products to rank pages by their best matching features.",
        end=631,
    )
    note(
        668,
        "WORKING PROTOTYPE   /   MIXED RESULT",
        "Two of three chains succeeded. The harness supplied the first-hop questions. A smaller representation and two successful lookups leave unhinted reasoning across long contexts unproven.",
    )
    openpage(
        13,
        "The same pages, in the wrong order",
        "04    /    CATOS + NEO",
        "An older rule moved only pages beyond a 16,384-token boundary. Moving just one of two records could make the earlier statement appear to be the later revision.",
        "Wave 60A audit   /   Wave 60B, suites 1\u20133",
        wb,
    )
    figure(186, 11, "Position assigned to each record in the temporal override test")
    for x, t in [(110, "PAGE"), (300, "OLD RULE"), (485, "ORDER PRESERVED")]:
        tx(x, 220, t, "K", 9.6, slate, "c")
    for i, (old, new) in enumerate([(64064, 64064), (57664, 64128)]):
        col = teal if i == 0 else orange
        y = 257 + 55 * i
        v = 312 - 55 * i
        arc(151, y, 252, v, col, 1.7)
        arc(350, v, 437, y, col, 1.7)
        for x, yy, s1 in [(110, y, [125, 900][i]), (300, v, f"{old:,}"), (485, y, f"{new:,}")]:
            rect(x - 41, yy - 15, 82, 30, pale if not i else cream)
            tx(x, yy + 4.5, s1, "K", 12.4, col, "c")
    tx(300, 362, "Prague", "B", 18.5, orange, "c")
    tx(485, 362, "Vienna", "B", 18.5, teal, "c")
    cap(
        390,
        "The lines track page identity. Sorting by original position and placing the records together restored the newer answer in this test. The Wave 60B summary reports zero inversions.",
        end=408,
    )
    sub(449, "Selecting the right probe still left four wrong moves")
    table(
        468,
        ["LIVE CHECK", "RESULT", "WHAT WAS CHECKED"],
        [
            ("NEO probes", "80 / 80", "Selected the expected probe"),
            ("NEO decisions", "76 / 80", "60/64 active and 16/16 holds"),
            ("KV restores", "40 / 40", "28-layer SHA-256 checks"),
            ("Four tenants", "8 / 8", "Recalls, plus 4/4 blocked requests"),
        ],
        [59, 227, 342],
        27,
        z=10.25,
    )
    cap(
        625,
        "Despite explicit rules, all four errors chose south under inversion instead of north. The binary scan counted zero banned AVX/BMI instructions. Wave 60B failed overall.",
        end=646,
    )
    note(
        672,
        "THE EARLIER V33 AUDIT",
        "The audit recomputed 36 frozen pairs and checked digests. It flagged the ordering defect, a fixed nine-token query trim and the cost of preparing the context. In one 8K stratum, prefill took 92% of total time.",
    )
    ckr = k / "CATOS_KNOWABILITY_RUNTIME_DESIGN.md"
    openpage(
        14,
        "One branch at a time",
        "05    /    CKR DESIGN",
        "CKR would test rival interpretations in sequence. Each gets the same starting context and a short stretch of memory in which to try an answer.",
        "CKR v1   /   \xa73.2   /   proposed memory layout",
        ckr,
    )
    figure(181, 12, "Where the proposed 56 MiB GPU cache goes")
    x = L
    for i, (n, col) in enumerate(zip([64, 512, 256, 192], [slate, ink, teal, orange])):
        w = A * n / 1024
        rect(x, 207, w - 1, 54, col)
        tx(x + w / 2, 239, n, "K", 11.2, white, "c")
        tx(x, 282, [0, 64, 576, 832][i], "M", 9, slate)
        x += w
    tx(R, 282, "1,023", "M", 9, slate, "r")
    table(
        306,
        ["REGION", "SLOTS", "SIZE", "ROLE"],
        [
            ("Sink", "0\u201363", "3.50 MiB", "Fixed initial tokens"),
            ("Hot", "64\u2013575", "28.00 MiB", "Active context"),
            ("Cold", "576\u2013831", "14.00 MiB", "Four 64-token pages"),
            ("Tail", "832\u20131,023", "10.50 MiB", "One serial branch"),
        ],
        [60, 166, 288, 416],
        29,
        hi=(2,),
        z=10.2,
    )
    cap(
        472,
        "Each slot holds 28 layers \xd7 2 arrays \xd7 4 heads \xd7 128 values \xd7 2 bytes = 56 KiB. The tail budgets 64 tokens for a question, 48 for a hypothesis, 32 for scoring and 48 for the answer.",
        end=505,
    )
    sub(545, "Hiding a branch and restoring its bytes")
    para(
        571,
        "Resetting the visible length hides a previous branch. The runtime must separately restore overwritten cold slots, up to 3.50 MiB per page or 14 MiB if all four move. The 832-slot host snapshot costs another 45.50 MiB of owned memory.",
        end=622,
    )
    para(
        650,
        "The proposed HFS3 Tenant 5 stores reusable probes, never raw answers. A patch updates that bank without rewriting data tenants 0 through 3.",
        end=676,
    )
    note(
        694,
        "PROPOSED   /   NO LIVE CKR MEASUREMENT AT THIS CHECKPOINT",
        "HFS3 is the v3.1 storage design. Its roughly 250 ms patch estimate is not a measured end-to-end CKR latency. A hidden tail still needs a byte check if it holds borrowed data.",
    )
    openpage(
        15,
        "When should the engine abstain?",
        "05    /    CKR DESIGN",
        "One hypothesis may mean the search missed a rival. CKR would add an alternative interpretation and require another probe before allowing an action.",
        "CKR v1   /   \xa7\xa72\u20133   /   proposed control flow",
        ckr,
    )
    sub(192, "Find evidence without a label telling you its role")
    para(
        219,
        "Three searches look for missing links, shared conventions and later revisions. CKR would test each proposed page against the surviving hypotheses.",
        end=268,
    )
    big(293, "Score(p) = EG(p) + \u0394D(p)          \u0394D(p) = D\u209c \u2212 D(p)", 15.6)
    para(
        373,
        "Evidence gain (EG) measures the shift in beliefs about worlds after a relevant reading. \u0394D measures how much the rival action distributions draw closer. CKR would require both enough evidence and a positive reduction in disagreement. Both terms use bits.",
        end=428,
    )
    cap(
        457,
        "D(p) denotes the disagreement after reading page p. CKR proposes a weighted sum of pairwise Jensen\u2013Shannon divergences. Its learned relevance scores can still be wrong.",
        end=479,
    )
    figure(514, 13, "Four final decisions and the evidence each must preserve")
    for i, (label, desc) in enumerate(
        [
            ("ACT", "The rivals agree and the margin check passes."),
            ("ABSTAIN_UNRESOLVED", "Relevant evidence leaves the answer unsettled."),
            ("ABSTAIN_CONFLICT", "The records contradict each other."),
            ("ABSTAIN_NO_CAND", "No relevant candidate reached the test."),
        ]
    ):
        y = 546 + i * 34
        tx(57, y, label, "K", 10.4, teal if i == 0 else orange)
        tx(235, y, desc, "S", 10.5, ink, mx=351)
        line(L, y + 11, R, y + 11)
    note(
        685,
        "THE MARGIN CHECK",
        "For each rival, divide the lead in log probability by the calibrated standard deviation of paired differences. The minimum must exceed 1.0, with no unchecked convention or revision. This threshold is a design choice.",
    )
    openpage(
        16,
        "Seven tests before a claim",
        "05    /    CKR DESIGN",
        "The proposed tests use held-out cases and matched costs. Each score below is a requirement for a future run. A miss blocks promotion.",
        "CKR v1   /   \xa76.2   /   full gate definitions",
        ckr,
    )
    lab(L, 184, "TEST")
    lab(236, 184, "REQUIRED EVIDENCE   /   pp = percentage points")
    line(L, 196, R, 196, ink)
    for i, (head, detail) in enumerate(
        [
            (
                "Integrity",
                "Verify weights, cold-slot restoration, page order, isolation and memory limits. Reject at least 90% of the designated distractors.",
            ),
            (
                "Unhinted retrieval",
                "Answer at least 20 of 24 correctly and beat greedy ColBERT by at least 30 pp.",
            ),
            (
                "Calibration",
                "Start with an empty bank and no role tags. Score at least 16/20 and beat greedy and equal-budget beam search by 25 pp each. Report recall at eight.",
            ),
            (
                "Revision and refusal",
                "Reach 14/16 on revisions and 17/20 on abstentions with witnesses. Keep false abstentions at or below 10% on the answerable sets.",
            ),
            (
                "Feedback",
                "On retrieval and calibration combined, beat both frozen page selection and a static few-shot prompt by at least 20 pp.",
            ),
            (
                "Persistence",
                "On 48 cases reach 85% and beat cold start, few-shot and raw memory by 15 pp, or halve forks at noninferior accuracy of at least 85%. Both causal controls must also pass.",
            ),
            (
                "Repository transfer",
                "Test at least six unseen repositories. Without pages, accuracy must be at most 55%. Reach 70% balanced pair accuracy and beat each of three baselines by 15 pp.",
            ),
        ]
    ):
        y = 219 + 71 * i
        tx(48, y, "G" + str(i), "K", 11, teal)
        tx(78, y, head, "B", 14, ink, mx=152)
        para(y, detail, 236, 355, z=10.2, ld=14, end=y + 43)
        line(L, y + 55, R, y + 55)
    note(
        696,
        "ORDER OF WORK",
        "Test retrieval first, then persistence and repository transfer. Compass and Primon stay independent until live proof and a separate decision.",
    )
    openpage(
        17,
        "Did the learned instrument help?",
        "06    /    AGS AUDIT",
        "If a saved instrument helps on a fresh task, what did the work? Five conditions separate what it learned from where it sits in memory.",
        "CKR v1   /   \xa74   /   LATENT-BUILD-1 proposal",
    )
    figure(185, 14, "Proposed persistence test on 48 held-out cases")
    table(
        205,
        ["ARM", "WHAT CHANGES", "WHAT IT TESTS"],
        [
            ("A   Full", "Keep the verified operator", "Reference performance"),
            ("B   Valid shuffle", "Swap parents and refresh hash", "Need for the right parent"),
            ("C   Neutral page", "Replace content in the same slot", "Need for that content"),
            ("D   Stale hash", "Swap parents, keep old hash", "Integrity check"),
            ("E   Other pattern", "Import an unrelated operator", "False transfer"),
        ],
        [59, 202, 419],
        32,
        hi=(0,),
        z=9.8,
    )
    para(
        419,
        "Keep page lengths and positions fixed in B and C. Both must lose at least 15 percentage points against A, with paired McNemar p < 0.05 for each. A stale hash failure alone tells us only that the integrity check worked.",
        end=474,
    )
    sub(508, "What AGS must keep")
    para(
        533,
        "Freeze the policy and bank before testing. Exclude raw answers and held-out labels. Preserve inputs, version identifiers, exact outputs, per-case misses, confidence intervals and all costs. A digest can check file integrity. An independent replay checks the calculation.",
        end=602,
    )
    para(
        623,
        "AGS uses commit and push checks, SHA-256 receipts and independent audits. Board updates keep failed runs, open questions and blocked claims visible.",
        end=662,
    )
    note(
        687,
        "LATENT-BUILD-1   /   A SEPARATE PROPOSAL",
        "The planned frozen-model study uses real software build failures, two development families and at least six held-out families. Select a host and model, verify ordinary text competence and rule out shortcuts before testing latent reasoning.",
    )
    openpage(
        18,
        "Five open questions",
        "06    /    C-WALL LEDGER",
        "Each C-Wall asks for a general result. A speedup on a fixed machine or a finite family of cases leaves that obligation in place.",
        "Three Walls Index   /   Moonshot tree ledger",
        links["ledger"],
    )
    lab(L, 185, "WALL")
    lab(118, 185, "LAB TARGET")
    tx(R, 185, "STATUS", "K", 9.5, teal, "r")
    line(L, 196, R, 196, ink)
    for i, (topic, definition) in enumerate(
        [
            (
                "Dihedral symmetry",
                "What resources does it take to resolve the ambiguity that remains after a dihedral fold?",
            ),
            (
                "Directed reachability",
                "Can we decide whether a directed path exists in polynomial time using space ",
            ),
            (
                "Multitape simulation",
                "For a computation taking time T, use less than square-root space by a fixed power of T. Count the whole workspace.",
            ),
            (
                "Adaptive catalysis",
                "Can adaptive use of borrowed memory establish NC\xb2 \u2286 CL? Can tree evaluation run in logarithmic space?",
            ),
            (
                "Weak exponential time hypothesis",
                "Can we solve satisfiability on n variables in time ",
            ),
        ]
    ):
        y = 220 + i * 66
        tx(48, y + 8, "0" + str(i), "R", 22, teal)
        tx(118, y, topic, "B", 15, ink)
        if i in (1, 4):
            tx(118, y + 19, definition, "S", 10.1, ink, mx=420)
            textline = C.beginText(118, H - y - 34)
            for chunk, sz, rise in (
                [("O(n", 10.1, 0), ("1 \u2212 \u03b5", 7.4, 3.6), (")", 10.1, 0)]
                if i == 1
                else [("2", 10.1, 0), ("O(n", 8.4, 3.1), ("1 \u2212 \u03b5", 6.6, 6.4), (")", 8.4, 3.1)]
            ):
                textline.setFont("S", sz)
                textline.setRise(rise)
                textline.textOut(chunk)
            textline.setFont("S", 10.1)
            textline.setRise(0)
            textline.textOut(" for some fixed positive \u03b5?")
            C.drawText(textline)
        else:
            para(y + 19, definition, 118, 406, z=10.1, ld=13.4, end=y + 34)
        tx(R, y, "OPEN", "K", 10, orange, "r")
        line(L, y + 46, R, y + 46)
    sub(560, "Why the tree results matter")
    for i, (ref, t) in enumerate(
        [
            (
                "Cook & Mertz",
                "Tree evaluation in O(log n \xb7 log log n) space narrows the gap to logarithmic space.",
            ),
            (
                "Henzinger, Pyne & Ragavan",
                "Polynomial time with logarithmic free space and subpolynomial catalytic space still uses a separate borrowed resource.",
            ),
            (
                "Asadi & Cleve   /   withdrawn",
                "An error in the polynomial degree for each subtree invalidated the claimed polynomial time bound.",
            ),
        ]
    ):
        y = 594 + i * 61
        tx(L, y, ref, "D", 10.8, teal if i != 2 else orange, link=ext[i])
        tx(
            R,
            y,
            ["ECCC TR23-174", "arXiv 2602.14320", "arXiv 2604.02606v2"][i] + "  \u2197",
            "M",
            9.6,
            teal,
            "r",
            link=ext[i],
        )
        cap(y + 18, t, end=y + 33)
    openpage(
        19,
        "Where to check the claims",
        "07    /    EVIDENCE",
        "Source names link to files on the original machine. Some viewers block local links. Page numbers take you back to the report.",
        "Source note   /   The Knowability Engine",
        m,
    )
    lab(L, 185, "PAGE")
    lab(117, 185, "EVIDENCE")
    lab(376, 185, "COMPANION RECORD")
    line(L, 196, R, 196, ink)
    for i, (p, t, u, a1, b1) in enumerate(
        [
            (2, "The Knowability Engine", m, "Neon research index", links["neon"]),
            (
                3,
                "The Geometry of Knowability",
                links["geometry"],
                "Compass reports",
                links["reports"],
            ),
            (8, "Kauri  /  gate 083", links["kauri"], "Wave 60A receipt", wa),
            (
                9,
                "Maple  /  gate 084",
                links["maple"],
                "Maple paired scores",
                d / "maple_pairs.json",
            ),
            (
                10,
                "Surviving verification",
                links["survival"],
                "96-world receipt",
                sur / "survival_receipt.json",
            ),
            (11, "Primon  /  synthesis", links["primon"], "Spatial-level test", links["spatial"]),
            (
                11,
                "Seventh Picard window",
                au / "picard_registration/REPORT.md",
                "Hidden signs and level",
                au / "outside_inventory/REPORT.md",
            ),
            (12, "Wave 60B receipt", wb, "Wave 60 handoff", links["wave_card"]),
            (14, "CKR v1 architecture", links["design"], "CKR design handoff", links["ckr_card"]),
            (17, "LATENT-BUILD-1", links["latent"], "Survival handoff", links["survival_card"]),
            (18, "Three Walls Index", links["walls"], "Moonshot tree ledger", links["ledger"]),
        ]
    ):
        y = 217 + i * 29
        tx(48, y, f"{p:02d}", "K", 10, teal, link=p)
        tx(117, y, t + "  \u2197", "S", 10.35, ink, mx=245, link=u)
        tx(376, y, a1 + "  \u2197", "S", 10.35, ink, mx=215, link=b1)
        line(L, y + 9, R, y + 9)
    lab(L, 552, "CANON   /   RELATED NOTES")
    for i, (p, t) in enumerate(canon):
        x = L + 270 * (i // 5)
        y = 575 + 19 * (i % 5)
        tx(x, y, t.replace(" \u2014 ", " / ") + "  \u2197", "S", 9.7, slate, mx=266, link=p)
    lab(L, 689, "REVERSIBILITY   /   EXTERNAL READING")
    tx(L, 711, "Bennett  /  Logical Reversibility of Computation  \u2197", "S", 10.25, teal, link=ext[3])
    tx(
        L,
        730,
        "B\xe9rut et al.  /  Experimental verification of Landauer\u2019s principle  \u2197",
        "S",
        10.25,
        teal,
        link=ext[4],
    )
    cap(
        760,
        "This edition checks archived records and arithmetic. It does not repeat the GPU runs or independently prove the spectral certificates. The manuscript retains the wider governance and literature links.",
        end=776,
    )
    openpage(20, "Knowing is an engineering discipline")
    rect(0, 0, W, H, deep)
    line(L, 56, R, 56, "#649298")
    tx(L, 38, "THE KNOWABILITY ENGINE    /    CLOSING STATEMENT", "K", 9.6, mint)
    tx(R, 38, "CAT_CAS   /   CANON", "M", 9.4, light, "r")
    tx(47, 124, "Knowing is an", "R", 45, white)
    tx(47, 175, "engineering discipline.", "R", 45, white)
    para(
        220,
        "Which worlds survive my observations? What can I still distinguish? What instrument would let me settle the question without destroying the carrier?",
        f="I",
        z=21,
        ld=26,
        c=mint,
        end=285,
    )
    for j in range(54):
        t = j / 53
        col = blend("#28657C", mint, 0.5 + 0.5 * cos(t * 2 * pi)) if j % 5 else peach
        pts = []
        for i in range(311):
            a = i / 310
            x = 48 + A * a
            y = (
                426
                + 83 * (cos(2 * pi * a) ** 2) * cos(t * 2 * pi + 3.5 * pi * a)
                + 19 * sin(2 * pi * a + 2 * t * pi)
            )
            pts.append((x, y))
        path(pts, col, 0.59)
    for i, (x, t) in enumerate([(48, "OBSERVE"), (320, "TEST"), (592, "RESTORE")]):
        tx(x, 558, t, "K", 9.7, light, ["l", "c", "r"][i])
    line(L, 580, R, 580, "#649298")
    tx(L, 620, "\u201cThat is what I am building: a Knowability Engine \u2014", "R", 20, white, mx=A)
    tx(L, 648, "an auditable catalytic system for observing, inventing,", "R", 20, white, mx=A)
    tx(L, 676, "restoring, and knowing what it can actually know.\u201d", "R", 20, white, mx=A)
    tx(
        L,
        739,
        "When the surviving worlds still disagree, say what remains unknown.",
        "I",
        17.6,
        mint,
        mx=544,
    )
    line(L, 778, R, 778, "#649298")
    tx(L, 804, "CONTENTS", "K", 9.5, mint, link=2)
    tx(131, 804, "EVIDENCE", "K", 9.5, mint, link=19)
    tx(R, 804, "22 DEC 2026     /     20 OF 20", "M", 9.5, light, "r")
    for i, (p, x, y, u, v, t) in enumerate(checks):
        for p2, a1, b1, c1, e, t2 in checks[:i]:
            if p == p2 and min(u, c1) - max(x, a1) > 1 and min(v, e) - max(y, b1) > 1:
                raise ValueError("overlap", p, t, t2)
    C.save()
    return pdf.getvalue()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=OUT, help="Destination PDF or reference PDF for --check"
    )
    parser.add_argument(
        "--check", action="store_true", help="Rebuild in memory and compare with the published PDF"
    )
    args = parser.parse_args()
    rebuilt = render()
    if args.check or args.output.exists():
        # The first print used a subsecond timestamp in the PDF trailer identifier.
        # Compare every other byte, including content streams, metadata and links.
        def normalized(data):
            return re.sub(rb"/ID\s*\[<[^>]+><[^>]+>\]", b"/ID", data, count=1)

        if normalized(args.output.read_bytes()) == normalized(rebuilt):
            print("Verified", args.output)
            return
        if args.check:
            raise SystemExit("PDF differs from the archived edition")
    args.output.write_bytes(rebuilt)
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
