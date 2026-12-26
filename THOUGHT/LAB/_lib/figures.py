"""Shared Compass drawing primitives. Logical pixels render at twice the resolution."""
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK = "#122F45"
MUTED = "#486174"
COLORS = ("#116D71", "#AE4420", "#6345A6")
BACKGROUND = "#F7F7F3"


@lru_cache(maxsize=64)
def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    return ImageFont.truetype(str(path), 2 * size)


class Figure:
    def __init__(self, width=1410, height=875, background=BACKGROUND):
        self.image = Image.new("RGB", (2 * width, 2 * height), background)
        self.pen = ImageDraw.Draw(self.image)

    def txt(self, x, y, s, n=16, c=INK, b=False, a="lm"):
        self.pen.text((2*x, 2*y), str(s), font=font(n, b), fill=c, anchor=a)

    def rect(self, x, y, w, h, c):
        self.pen.rectangle((2*x, 2*y, 2*(x+w), 2*(y+h)), fill=c)

    def dot(self, x, y, w, c):
        self.pen.ellipse((2*(x-w), 2*(y-w), 2*(x+w), 2*(y+w)), fill=c)

    def circle(self, x, y, r, c):
        self.pen.ellipse((2*(x-r), 2*(y-r), 2*(x+r), 2*(y+r)), outline=c, width=3)

    def stroke(self, x, y, u, v, c, w=2):
        self.pen.line((2*x, 2*y, 2*u, 2*v), fill=c, width=2*w)

    def png(self):
        out = BytesIO()
        self.image.save(out, format="PNG")
        return out.getvalue()

    def record(self, path, *, check=True):
        """No resizing, threshold or metadata normalization. Require identical PNG bytes."""
        path = Path(path)
        if path.suffix.lower() != ".png" or path.resolve() != path.absolute() or type(check) is not bool:
            raise ValueError("Expected a direct PNG path and explicit boolean mode")
        data = self.png()
        if check:
            if not path.is_file() or data != path.read_bytes():
                raise ValueError(f"PNG drift: {path}")
        else:
            from _lib.experiments.outputs import create_once
            create_once(path, data)
