"""Render the same ordered readings. Inspection and capture share one drawing function."""
from _lib.figures import COLORS, Figure
from .measurement import readings


def render(root):
    values = readings(root)
    fig = Figure(80 + len(values) * 50, 156)
    fig.txt(20, 18, "Reading by index", 13, b=True)
    for i, value in enumerate(values):
        if not 0 <= value <= 5:
            raise ValueError("Reading outside the example 0-5 scale")
        x = 40 + i * 50
        fig.rect(x, 125 - 16 * value, 28, 16 * value, COLORS[0])
        fig.txt(x + 14, 138, i, 11, a="mm")
        fig.txt(x + 14, 116 - 16 * value, value, 11, a="mm")
    return fig
