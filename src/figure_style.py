"""Shared figure style: journal sizes, fonts, and colours."""
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

MM = 1 / 25.4
WIDTH_SINGLE = 90 * MM
WIDTH_ONE_HALF = 140 * MM
WIDTH_DOUBLE = 190 * MM

# ColorBrewer RdBu: blue and red primaries with light and dark steps. No black or yellow for data marks;
# grey only for guide lines and backgrounds.
DARK_BLUE = "#053061"
BLUE = "#2166AC"
MID_BLUE = "#4393C3"
LIGHT_BLUE = "#92C5DE"
DARK_RED = "#67001F"
RED = "#B2182B"
MID_RED = "#D6604D"
LIGHT_RED = "#F4A582"
GREY = "#7F7F7F"
BACKGROUND = "#F0F0F0"

OBSERVED = {"color": DARK_BLUE, "linestyle": "-", "linewidth": 1.2, "marker": None}
# Colour, line style, and marker together keep the five models distinct in colour-vision deficiency and grayscale.
MODEL_STYLE = {
    "CNN-LSTM": {"color": RED, "linestyle": "-", "marker": "o"},
    "LSTM": {"color": MID_BLUE, "linestyle": "--", "marker": "s"},
    "CNN": {"color": MID_RED, "linestyle": "-.", "marker": "^"},
    "Temporal LSTM": {"color": LIGHT_BLUE, "linestyle": ":", "marker": "D"},
    "ARIMA": {"color": LIGHT_RED, "linestyle": (0, (1, 1)), "marker": "v"},
}
INTERVAL_ALPHA = 0.25
SEQUENTIAL_CMAP = "Blues"
DIVERGING_CMAP = LinearSegmentedColormap.from_list("rdbu", [
    "#2166AC", "#4393C3", "#92C5DE", "#D1E5F0", "#F7F7F7",
    "#FDDBC7", "#F4A582", "#D6604D", "#B2182B"])


def apply_style():
    """Set matplotlib defaults to the journal figure style."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
    })


def save_figure(figure, name, directory=None, tight=True):
    """Save a figure as a 600 dpi PNG under figures/.

    tight=False keeps the exact canvas size (diagrams drawn in mm at print width).
    """
    from pathlib import Path

    directory = Path(directory) if directory else Path(__file__).resolve().parents[1] / "figures"
    directory.mkdir(exist_ok=True)
    figure.savefig(directory / f"{name}.png", dpi=600, bbox_inches="tight" if tight else None)
