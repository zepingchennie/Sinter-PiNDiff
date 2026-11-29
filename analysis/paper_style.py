"""Shared style of Fig. 12 (ablation.py), Fig. 13 (g0_sensitivity_eval.py) and Supplementary Fig. S1 (cv_folds.py),
matched to the prediction grids of Figs. 4-8 (analysis/*_plot_grid.py): DejaVu Sans, black text, a full black axes
box, no grid; 14 pt tick, legend and annotation text, 16 pt axis labels, titles and panel letters; PNG at 300 dpi.

Printed text size scales with (font size) / (figure width): Figs. 4-8 are 12.5-14.5 in wide at the full text width, so a
figure placed at the full text width should be drawn about 14 in wide.

Not a script: imported by the three scripts above.
"""
import matplotlib.pyplot as plt

TICK = 14
LEGEND = 14
LABEL = 16
DPI = 300
WIDTH = 14.0   # [in], figure width for \includegraphics[width=\textwidth]

DENSITY_LABEL = "Density, % T.D."
GRAIN_LABEL = r"Grain size, $\mu$m"
TIME_LABEL = "Time, Min"
LEGEND_KW = dict(frameon=True, fontsize=LEGEND)


def apply():
    """Set the rcParams of the style (call before creating the figure)."""
    plt.rcParams.update({
        "font.size": TICK,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.labelsize": LABEL,
        "axes.titlesize": LABEL,
        "xtick.labelsize": TICK,
        "ytick.labelsize": TICK,
        "legend.fontsize": LEGEND,
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.edgecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.linewidth": 0.8,
        "axes.grid": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.dpi": DPI,
        "savefig.facecolor": "white",
    })


def panel_letter(ax, letter, x=-0.12, y=1.04):
    """Bold panel letter '(a)' above the top-left corner of the axes."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=LABEL, fontweight="bold", va="bottom", ha="left")
