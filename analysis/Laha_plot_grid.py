"""Figs. 7 and 8: Sinter-PiNDiff predictions for CaO-doped ThO2 (Laha and Das 1971).

Fig. 7: density vs time for every condition; Fig. 8: grain size vs time for the conditions with grain-size data
(1500-1600 C). Rows = hold temperature, columns = CaO mol%; ensemble mean +- 3 sd (ddof 0) and the measurements
(filled markers = training condition, open = testing condition).

Reads <runs>/<run folder>/checkpoints/{Datamt_test_epoch<epoch>_pytree,data_test}.hdf5. Without arguments: the
Sinter-PiNDiff run of Table 4 (output_PiNDiff_table4/Laha) -> paper_plot/tho2_cao_density_predictions.png and
tho2_cao_grain_size_predictions.png. With a run folder: that run -> <runs>/<folder>/plots/
tho2_cao_density_predictions_epoch<epoch>.png and tho2_cao_grain_size_predictions_epoch<epoch>.png.

<runs> = trained_models/ or $SINTER_RUNS (see runs_root.py).

usage: python analysis/Laha_plot_grid.py [run folder under <runs>] [epoch]
"""
import argparse
import os
import pickle

os.environ.setdefault('JAX_PLATFORMS', 'cpu')   # the pickles hold JAX arrays; reading them needs no GPU

import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from runs_root import RUNS_ROOT   # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('folder', nargs='?', help='run folder under the runs folder (default: output_PiNDiff_table4/Laha)')
parser.add_argument('epoch', nargs='?', type=int, default=1000, help='epoch of the test-mode rollout (default 1000)')
args = parser.parse_args()

paper_figure = args.folder is None
folder = args.folder or 'output_PiNDiff_table4/Laha'
folder = folder if 'output_' in folder else 'output_' + folder

# plot units and style
TIME = 1 / 60          # s -> min
DENSITY = 100          # fraction -> % T.D.
GRAIN = 1e6            # m -> um
KELVIN = 273           # the pickles store T [K] = T [C] + 273
STD_ORD = 3            # ensemble band = mean +- STD_ORD * ensemble sd
FONTSIZE, LABEL_SIZE = 14, 16
COLORS = {'density': '#4DA6FF', 'grain': '#F08080'}

# ---- data -------------------------------------------------------------------------------------------------------
ckpt = os.path.join(RUNS_ROOT, folder, 'checkpoints')
with open(os.path.join(ckpt, f'Datamt_test_epoch{args.epoch}_pytree.hdf5'), 'rb') as f:
    Datamt = pickle.load(f)
with open(os.path.join(ckpt, 'data_test.hdf5'), 'rb') as f:
    Data_Exp = pickle.load(f)


def ensemble(x):
    """Ensemble mean and sd (ddof 0) over the members (axis 0), as NumPy arrays. Reduced with jax.numpy, whose float32
    sums can differ from NumPy's in the last bit."""
    return np.asarray(jnp.mean(x, axis=0)), np.asarray(jnp.std(x, axis=0))


# Ensemble mean and sd in plot units. Fields are [member, time, case, nx, nz]; all cells are identical.
t, _ = ensemble(Datamt['time'] * TIME)                               # [time], min
mu, sd = {}, {}
for key, scale in (('density', DENSITY), ('grain', GRAIN)):
    mu[key], sd[key] = ensemble(Datamt[key][..., 0, 0] * scale)      # [time, case]
x_cao = ensemble(Datamt['x_dopant'][..., 0, 0])[0][-1]                # [case], mol%
temp = ensemble(Datamt['Temperature'][..., 0, 0] - KELVIN)[0][-1]     # [case], C

# Observations [t, value, ...]: values to plot units in place; time stays in s.
for c in Data_Exp['case_list']:
    for key, a in (('rho_t', DENSITY), ('grain_t', GRAIN)):
        if key in Data_Exp[c]:
            obs = np.array(Data_Exp[c][key])
            obs[:, 1] *= a
            Data_Exp[c][key] = obs


# ---- helpers ----------------------------------------------------------------------------------------------------
def obs_style(case_name, markersize):
    """Filled markers for training data, open for testing data; drawn above the prediction line and band."""
    face = 'black' if case_name in Data_Exp['cases_train'] else 'none'
    return dict(marker='o', markerfacecolor=face, markeredgecolor='black', linestyle='None', markersize=markersize,
                zorder=3)


def plot_pred(ax, x, m, s, color):
    """Ensemble mean (line) and mean +- STD_ORD sd (band)."""
    ax.plot(x, m, color=color)
    ax.fill_between(x, m - STD_ORD * s, m + STD_ORD * s, color=color, alpha=0.15)


def add_legend(fig, color, y):
    """Figure legend below the panels, at height y in figure coordinates."""
    handles = [
        mlines.Line2D([], [], color='black', marker='o', linestyle='None', markersize=5,
                      markerfacecolor='black', label='Training data'),
        mlines.Line2D([], [], color='black', marker='o', linestyle='None', markersize=5,
                      markerfacecolor='none', markeredgecolor='black', label='Testing data'),
        mlines.Line2D([], [], color=color, linestyle='-', label='Model prediction'),
        mpatches.Patch(color=color, alpha=0.15, label=rf'Ensemble disagreement ($\pm{STD_ORD}\sigma$)'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, y), fontsize=LABEL_SIZE)


def save(fig, paper_name):
    """Save to paper_plot/<paper_name> (manuscript figure) or to the run's plots/<paper_name stem>_epoch<epoch>.png."""
    png = (os.path.join(ROOT, 'paper_plot', paper_name) if paper_figure
           else os.path.join(RUNS_ROOT, folder, 'plots', paper_name.replace('.png', f'_epoch{args.epoch}.png')))
    os.makedirs(os.path.dirname(png), exist_ok=True)
    fig.savefig(png, bbox_inches='tight', dpi=300)
    print('wrote', png)


def plot_grid(field, obs_key, cases, markersize, legend_y, y_label, paper_name):
    """One panel per condition (cases in order, row by row): columns = CaO mol%, rows = hold temperature (labelled on
    the right)."""
    n_cols = len({round(float(x_cao[c]), 2) for c in cases})
    n_rows = -(-len(cases) // n_cols)
    plt.close('all')
    plt.rcParams['font.size'] = FONTSIZE
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, n_rows * 3), gridspec_kw={'wspace': 0, 'hspace': 0},
                             sharey=True, sharex=True)
    for i, ax in enumerate(axes.flatten()):
        if i >= len(cases):
            ax.set_visible(False)
            continue
        row, col = divmod(i, n_cols)
        c = cases[i]
        name = Data_Exp['case_list'][c]
        plot_pred(ax, t, mu[field][:, c], sd[field][:, c], COLORS[field])
        obs = Data_Exp[name][obs_key]
        ax.plot(obs[:, 0] * TIME, obs[:, 1], **obs_style(name, markersize))
        if row == 0:
            ax.set_title(f'{round(float(x_cao[c]), 2)}', fontsize=LABEL_SIZE)
        if col != 0:
            ax.tick_params(left=False)
        if col == n_cols - 1:   # hold temperature on the right of the row
            ax2 = ax.twinx()
            ax2.set_ylabel(f'{int(temp[c])}', rotation=90)
            ax2.set_yticks([])
            ax.tick_params(left=False)   # twinx turns the left ticks of ax back on
        if row != n_rows - 1:
            ax.tick_params(axis='x', which='both', bottom=False, labelbottom=False)

    fig.supxlabel('Time, Min', fontsize=LABEL_SIZE)
    fig.supylabel(y_label, fontsize=LABEL_SIZE)
    fig.suptitle(r'$x_{CaO}$, mol%', fontsize=LABEL_SIZE)
    fig.text(1, 0.5, r'Temperature, $^\circ$C', va='center', rotation=90, fontsize=LABEL_SIZE)
    add_legend(fig, COLORS[field], legend_y)
    fig.tight_layout()
    save(fig, paper_name)


cases = np.lexsort((x_cao, temp))   # by hold temperature, then composition
plot_grid('density', 'rho_t', cases, 7, -0.04, 'Density, % T.D.', 'tho2_cao_density_predictions.png')
plot_grid('grain', 'grain_t', [c for c in cases if 'grain_t' in Data_Exp[Data_Exp['case_list'][c]]], 6, -0.05,
          r'Grain size, $\mu$m', 'tho2_cao_grain_size_predictions.png')
