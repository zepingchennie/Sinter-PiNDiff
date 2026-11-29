"""Fig. 4: Sinter-PiNDiff predictions for MgO (Gupta 1971).

Density (top) and grain size (bottom) vs time, one column per hold temperature: ensemble mean +- 3 sd (ddof 0) and the
measurements (filled markers = training condition, open = testing condition); 1650 C has no grain-size data.

Reads <runs>/<run folder>/checkpoints/{Datamt_test_epoch<epoch>_pytree,data_test}.hdf5. Without arguments: the
Sinter-PiNDiff run of Table 4 (output_PiNDiff_table4/Gupta) -> paper_plot/mgo_temporal_predictions.png. With a run
folder: that run -> <runs>/<folder>/plots/mgo_temporal_predictions_epoch<epoch>.png.

<runs> = trained_models/ or $SINTER_RUNS (see runs_root.py).

usage: python analysis/Gupta_plot_grid.py [run folder under <runs>] [epoch]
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
PAPER_PNG = 'mgo_temporal_predictions.png'

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('folder', nargs='?', help='run folder under the runs folder (default: output_PiNDiff_table4/Gupta)')
parser.add_argument('epoch', nargs='?', type=int, default=1000, help='epoch of the test-mode rollout (default 1000)')
args = parser.parse_args()

paper_figure = args.folder is None
folder = args.folder or 'output_PiNDiff_table4/Gupta'
folder = folder if 'output_' in folder else 'output_' + folder

# plot units and style
TIME = 1 / 60          # s -> min
DENSITY = 100          # fraction -> % T.D.
GRAIN = 1e6            # m -> um
KELVIN = 273           # the pickles store T [K] = T [C] + 273
STD_ORD = 3            # ensemble band = mean +- STD_ORD * ensemble sd
T_END = 1.1            # time axis up to T_END x the last observation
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
t, _ = ensemble(Datamt['time'] * TIME)                            # [time], min
mu, sd = {}, {}
for key, scale in (('density', DENSITY), ('grain', GRAIN)):
    mu[key], sd[key] = ensemble(Datamt[key][..., 0, 0] * scale)   # [time, case]
temp = ensemble(Datamt['Temperature'][..., 0, 0] - KELVIN)[0][-1]  # [case], C

# Observations [t, value, ...]: values to plot units in place; time stays in s.
for c in Data_Exp['case_list']:
    for key, a in (('rho_t', DENSITY), ('grain_t', GRAIN)):
        if key in Data_Exp[c]:
            obs = np.array(Data_Exp[c][key])
            obs[:, 1] *= a
            Data_Exp[c][key] = obs


# ---- helpers ----------------------------------------------------------------------------------------------------
def obs_style(case_name):
    """Filled markers for training data, open for testing data; drawn above the prediction line and band."""
    face = 'black' if case_name in Data_Exp['cases_train'] else 'none'
    return dict(marker='o', markerfacecolor=face, markeredgecolor='black', linestyle='None', markersize=6, zorder=3)


def plot_obs_and_pred(ax, name, obs_key, field, c):
    """Observations of one quantity and the prediction up to T_END x the last observation; returns the last
    observation time [min]."""
    t_obs = Data_Exp[name][obs_key][:, 0] * TIME
    ax.plot(t_obs, Data_Exp[name][obs_key][:, 1], **obs_style(name))
    t_max = np.max(t_obs)
    k = t <= t_max * T_END
    m, s = mu[field][:, c], sd[field][:, c]
    ax.plot(t[k], m[k], color=COLORS[field], zorder=2)
    ax.fill_between(t[k], (m - STD_ORD * s)[k], (m + STD_ORD * s)[k], color=COLORS[field], alpha=0.15, zorder=1)
    return t_max


plt.close('all')
plt.rcParams['font.size'] = FONTSIZE

# ---- density and grain size vs. time, one column per hold temperature -------------------------------------------
cases = np.argsort(temp)
fig, axes = plt.subplots(2, len(cases), figsize=(3.5 * len(cases), 6), gridspec_kw={'wspace': 0.0, 'hspace': 0.4},
                         sharey='row', sharex=False)
for i, c in enumerate(cases):
    ax_rho, ax_grain = axes[0, i], axes[1, i]
    name = Data_Exp['case_list'][c]

    t_max_rho = plot_obs_and_pred(ax_rho, name, 'rho_t', 'density', c)
    ax_rho.set_title(rf'{int(temp[c])}$^\circ$C', fontsize=LABEL_SIZE)
    if 'grain_t' in Data_Exp[name]:
        t_max_grain = plot_obs_and_pred(ax_grain, name, 'grain_t', 'grain', c)
    else:
        ax_grain.text(0.5, 0.5, 'No experimental data', horizontalalignment='center', verticalalignment='center',
                      transform=ax_grain.transAxes, fontsize=LABEL_SIZE, color='black')
        t_max_grain = t_max_rho

    # x-axis from just before t = 0 to T_END x the last observation
    ax_rho.set_xlim(-0.05 * t_max_rho, t_max_rho * T_END)
    ax_grain.set_xlim(-0.05 * t_max_grain, t_max_grain * T_END)

    if i == 0:
        ax_rho.set_ylabel('Density, % T.D.', fontsize=FONTSIZE)
        ax_grain.set_ylabel(r'Grain size, $\mu$m', fontsize=FONTSIZE)
    else:
        ax_rho.tick_params(left=False, labelleft=False)
        ax_grain.tick_params(left=False, labelleft=False)
    if i == len(cases) // 2:
        ax_rho.set_xlabel('Time, Min', fontsize=LABEL_SIZE)
        ax_grain.set_xlabel('Time, Min', fontsize=LABEL_SIZE)

fig.suptitle(r'Temperature, $^\circ$C', fontsize=LABEL_SIZE)
handles = [
    mlines.Line2D([], [], color='black', marker='o', linestyle='None', markersize=6, markerfacecolor='black',
                  label='Training data'),
    mlines.Line2D([], [], color='black', marker='o', linestyle='None', markersize=6, markerfacecolor='none',
                  markeredgecolor='black', label='Testing data'),
    mlines.Line2D([], [], color='black', marker='None', linestyle='-', label='Model prediction'),
    mpatches.Patch(color='gray', alpha=0.3, label=rf'Ensemble disagreement ($\pm{STD_ORD}\sigma$)'),
]
fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, -0.1), fontsize=FONTSIZE)

png = (os.path.join(ROOT, 'paper_plot', PAPER_PNG) if paper_figure
       else os.path.join(RUNS_ROOT, folder, 'plots', PAPER_PNG.replace('.png', f'_epoch{args.epoch}.png')))
os.makedirs(os.path.dirname(png), exist_ok=True)
fig.savefig(png, bbox_inches='tight', dpi=300)
print('wrote', png)
