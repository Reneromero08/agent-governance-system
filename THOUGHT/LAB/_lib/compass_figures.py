"""Compass call conventions backed by Figure. Coordinates are logical pixels."""
from _lib.figures import Figure


class AngleFigure(Figure):
    """Use the angular recurrence palette and argument order."""

    def __init__(self, width=1410, height=870, background="#F8F8F4"):
        super().__init__(width, height, background)

    def txt(self, x, y, t, size=16, col="#102C41", bold=False, anchor="lm"):
        super().txt(x, y, t, size, col, bold, anchor)

    rect_ = Figure.rect

    def axis(self, x, y, u, v, c="#CBD6D9"):
        self.stroke(x, y, u, v, c, 1)

    def line(self, x, y, u, v, c, w=3):
        self.stroke(x, y, u, v, c, w)

    def dot(self, x, y, r, c):
        super().dot(x, y, r, c)


class InstrumentFigure(Figure):
    """Study 290 puts the bold flag before the color."""

    def __init__(self, width=1200, height=880, background="#faf9f3"):
        super().__init__(width, height, background)

    def txt(self, x, y, s, n=16, b=False, color="#112b40", anchor="lm"):
        super().txt(x, y, s, n, color, b, anchor)

    def line(self, x, y, u, v, color, w=1):
        self.stroke(x, y, u, v, color, w)
