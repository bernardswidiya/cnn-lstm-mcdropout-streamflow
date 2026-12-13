"""Shared figure style: journal sizes, fonts, line weights, and colours."""
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

MM = 1 / 25.4
WIDTH_SINGLE = 90 * MM
WIDTH_ONE_HALF = 140 * MM
WIDTH_DOUBLE = 160 * MM
# Journal artwork limits: at most 16 x 20 cm, Times New Roman text, lines between 0.5 and 1 pt.
MAX_WIDTH_MM, MAX_HEIGHT_MM = 160, 200
LINE_MIN, LINE_MAX = 0.5, 1.0
SERIF = ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"]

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

OBSERVED = {"color": DARK_BLUE, "linestyle": "-", "linewidth": 1.0, "marker": None}
# Colour, line style, and marker together keep the four models distinct in colour-vision deficiency and grayscale.
MODEL_STYLE = {
    "CNN-LSTM": {"color": RED, "linestyle": "-", "marker": "o"},
    "LSTM": {"color": MID_BLUE, "linestyle": "--", "marker": "s"},
    "CNN": {"color": MID_RED, "linestyle": "-.", "marker": "^"},
    "Temporal LSTM": {"color": LIGHT_BLUE, "linestyle": ":", "marker": "D"},
}
INTERVAL_ALPHA = 0.25
SEQUENTIAL_CMAP = "Blues"
DIVERGING_CMAP = LinearSegmentedColormap.from_list("rdbu", [
    "#2166AC", "#4393C3", "#92C5DE", "#D1E5F0", "#F7F7F7",
    "#FDDBC7", "#F4A582", "#D6604D", "#B2182B"])


def apply_style():
    """Set matplotlib defaults to the journal figure style."""
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    serif = next((name for name in SERIF if name in available), "DejaVu Serif")
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": SERIF, "mathtext.fontset": "custom",
        "mathtext.rm": serif, "mathtext.it": f"{serif}:italic", "mathtext.bf": f"{serif}:bold", "mathtext.cal": "cmsy10",
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.0, "lines.markeredgewidth": 0.5, "patch.linewidth": 0.5,
        "hatch.linewidth": 0.5, "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
    })


def clamp_line_widths(figure, low=LINE_MIN, high=LINE_MAX):
    """Bring every visible line, edge, and marker edge into the journal range of 0.5 to 1 pt."""
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    def clamp(width):
        return min(max(width, low), high) if width > 0 else width

    for artist in figure.findobj():
        if isinstance(artist, Line2D):
            artist.set_linewidth(clamp(artist.get_linewidth()))
            artist.set_markeredgewidth(clamp(artist.get_markeredgewidth()))
        elif isinstance(artist, Patch):
            if artist.get_edgecolor()[3] > 0:
                artist.set_linewidth(clamp(artist.get_linewidth()))
        elif isinstance(artist, Collection):
            widths = artist.get_linewidths()
            if len(widths):
                artist.set_linewidths([clamp(w) for w in widths])


def save_figure(figure, name, directory=None, tight=True):
    """Save a figure as a 600 dpi PNG and an editable PDF under figures/.

    Line widths are first brought into the journal range. tight=False keeps the exact canvas size
    (diagrams drawn in mm at print width). The PDF keeps text as Times New Roman (TrueType) so it stays editable.
    """
    from pathlib import Path

    directory = Path(directory) if directory else Path(__file__).resolve().parents[1] / "figures"
    directory.mkdir(exist_ok=True)
    clamp_line_widths(figure)
    options = {"bbox_inches": "tight" if tight else None}
    figure.savefig(directory / f"{name}.png", dpi=600, **options)
    figure.savefig(directory / f"{name}.pdf", **options)
