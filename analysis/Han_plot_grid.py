"""Figs. 5 and 6: Sinter-PiNDiff predictions for Al-doped ZnO (Han et al. 2001).

Fig. 5: density (top) and grain size (bottom) vs time at 1200 C, one column per Al mol%; Fig. 6: density at 120 min vs
hold temperature, one panel per Al mol%. Ensemble mean +- 3 sd (ddof 0) and the measurements (filled markers =
training condition, open = testing condition).

Reads <runs>/<run folder>/checkpoints/{Datamt_test_epoch<epoch>_pytree,data_test}.hdf5. Without arguments: the
Sinter-PiNDiff run of Table 4 (output_PiNDiff_table4/Han) -> paper_plot/al_zno_1200c_temporal_predictions.png and
al_zno_120min_temperature_predictions.png. With a run folder: that run -> <runs>/<folder>/plots/
al_zno_1200c_temporal_predictions_epoch<epoch>.png and al_zno_120min_temperature_predictions_epoch<epoch>.png.

<runs> = trained_models/ or $SINTER_RUNS (see runs_root.py).

usage: python analysis/Han_plot_grid.py [run folder under <runs>] [epoch]
"""
import argparse
import os
import pickle

os.environ.setdefault('JAX_PLATFORMS', 'cpu')   # the pickles hold JAX arrays; reading them needs no GPU

import matplotlib
matplotlib.use('Agg')
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from runs_root import RUNS_ROOT   # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('folder', nargs='?', help='run folder under the runs folder (default: output_PiNDiff_table4/Han)')
parser.add_argument('epoch', nargs='?', type=int, default=1000, help='epoch of the test-mode rollout (default 1000)')
args = parser.parse_args()

paper_figure = args.folder is None
folder = args.folder or 'output_PiNDiff_table4/Han'
folder = folder if 'output_' in folder else 'output_' + folder

# plot units and style
TIME = 1 / 60          # s -> min
DENSITY = 100          # fraction -> % T.D.
GRAIN = 1e6            # m -> um
KELVIN = 273           # the pickles store T [K] = T [C] + 273
STD_ORD = 3            # ensemble band = mean +- STD_ORD * ensemble sd
T_GRID = 1200          # temperature [C] of the time-series grid
T_SNAPSHOT = 120       # time [min] of the density-vs-temperature grid
X_AL_GRID = [0.0, 0.08, 0.32, 0.60, 1.20]   # x_Al [mol%] panels of the density-vs-temperature grid
FONTSIZE, LABEL_SIZE = 14, 16
COLORS = {'density': '#4DA6FF', 'grain': '#F08080'}

# ---- data -------------------------------------------------------------------------------------------------------
ckpt = os.path.join(RUNS_ROOT, folder, 'checkpoints')
with open(os.path.join(ckpt, f'Datamt_test_epoch{args.epoch}_pytree.hdf5'), 'rb') as f:
    Datamt = pickle.load(f)
with open(os.path.join(ckpt, 'data_test.hdf5'), 'rb') as f:
    Data_Exp = pickle.load(f)

# Ensemble mean and sd in plot units. Fields are [member, time, case, nx, nz]; all cells are identical.
mu, sd = {}, {}
for key, a, b in (('density', DENSITY, 0), ('grain', GRAIN, 0), ('Temperature', 1, -KELVIN), ('x_dopant', 1, 0)):
    x = np.asarray(Datamt[key])[..., 0, 0] * a + b
    mu[key], sd[key] = x.mean(0), x.std(0)          # [time, case]
t = np.asarray(Datamt['time']).mean(0) * TIME       # [time], min
x_al = mu['x_dopant'][-1]                           # [case]
temp = mu['Temperature'][-1]                        # [case]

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


def x_al_label(x):
    """Al mol% as a panel title: '0', '0.08', ..."""
    return f'{int(x)}' if float(x).is_integer() else f'{x:.2f}'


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


plt.close('all')
plt.rcParams['font.size'] = FONTSIZE

# ---- density and grain size vs. time at T_GRID, one column per x_Al ---------------------------------------------
cases = np.where(np.abs(temp - T_GRID) < 1e-3)[0]
cases = cases[np.argsort(x_al[cases])]
fig, axes = plt.subplots(2, len(cases), figsize=(3 * len(cases), 6), gridspec_kw={'wspace': 0, 'hspace': 0.06},
                         sharey='row', sharex=True, squeeze=False)
for i, c in enumerate(cases):
    name = Data_Exp['case_list'][c]
    for ax, field, key, ms in ((axes[0, i], 'density', 'rho_t', 7), (axes[1, i], 'grain', 'grain_t', 6)):
        plot_pred(ax, t, mu[field][:, c], sd[field][:, c], COLORS[field])
        if key in Data_Exp[name]:
            obs = Data_Exp[name][key]
            ax.plot(obs[:, 0] * TIME, obs[:, 1], **obs_style(name, ms))
        if i:
            ax.tick_params(left=False, labelleft=False)
    axes[0, i].set_title(x_al_label(x_al[c]), fontsize=LABEL_SIZE)

fig.supxlabel('Time, Min', fontsize=LABEL_SIZE)
axes[0, 0].set_ylabel('Density, % T.D.', fontsize=LABEL_SIZE)
axes[1, 0].set_ylabel(r'Grain size, $\mu$m', fontsize=LABEL_SIZE)
fig.suptitle(r'$x_{Al}$, mol%', fontsize=LABEL_SIZE, y=0.98)
add_legend(fig, 'black', -0.1)
save(fig, 'al_zno_1200c_temporal_predictions.png')

# ---- density at T_SNAPSHOT vs. temperature, one panel per x_Al --------------------------------------------------
it = np.argmin(np.abs(t - T_SNAPSHOT))
fig, axes = plt.subplots(1, len(X_AL_GRID), figsize=(3 * len(X_AL_GRID), 3), gridspec_kw={'wspace': 0, 'hspace': 0},
                         sharey=True, sharex=True, squeeze=False)
for i, x_target in enumerate(X_AL_GRID):
    ax = axes[0, i]
    cases = np.where(np.abs(x_al - x_target) < 1e-3)[0]
    cases = cases[np.argsort(temp[cases])]
    for c in cases:
        name = Data_Exp['case_list'][c]
        obs = Data_Exp[name]['rho_t']
        j = np.argmin(np.abs(obs[:, 0] * TIME - T_SNAPSHOT))
        if abs(obs[j, 0] * TIME - T_SNAPSHOT) < 5:   # an observation within 5 min of T_SNAPSHOT
            ax.plot(temp[c], obs[j, 1], **obs_style(name, 7))
    if len(cases):
        plot_pred(ax, temp[cases], mu['density'][it, cases], sd['density'][it, cases], COLORS['density'])
    ax.set_title(x_al_label(x_target), fontsize=LABEL_SIZE)
    if i:
        ax.tick_params(left=False, labelleft=False)

fig.supxlabel(r'Temperature, $^\circ$C', fontsize=LABEL_SIZE, y=-0.1)
axes[0, 0].set_ylabel('Density, % T.D.', fontsize=LABEL_SIZE)
fig.suptitle(r'$x_{Al}$, mol%', fontsize=LABEL_SIZE, y=1.05)
add_legend(fig, COLORS['density'], -0.3)
save(fig, 'al_zno_120min_temperature_predictions.png')
