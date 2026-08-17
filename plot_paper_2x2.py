import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import jax
import jax.numpy as jnp

from utils.utils import PyTree

# ── Configuration ──────────────────────────────────────────────────────────────
# outFile_name = "output_ND_81015"
outFile_name = "output_ND_81317_1"
baseline_outFile_name = "output_ND_81317_para"
# outFile_name = "output_ND_data_all_cases_s"
epoch = 500
train_flag = 0
train_test = "train" if train_flag == 1 else ("val" if train_flag == 2 else "test")
std_ord = 3

time_unit_conv, D_rho_unit_conv, k_g_unit_conv = 1/60, 1e18, 1e18
grain_unit_conv, density_unit_conv, temperature_unit_conv, ramp_unit_conv = 1e9, 100, -273, 1

clr = ["#4C9ED9", "#2AA198", "#E67E22", "#C44E52", "#8172B2", "#34495E", "#F39C12"]


# ── Helper functions ───────────────────────────────────────────────────────────

def load_model(outFile_name, epoch, mode):
    if 'output_' not in outFile_name:
        outFile_name = "output_" + outFile_name
    HOME = os.getcwd()
    path = os.path.join(HOME, "output", outFile_name, "checkpoints")
    if mode == "train":
        Datamt = PyTree.load_model(path, name="Datamt_epoch{:d}".format(epoch))
    elif mode == 'val':
        Datamt = PyTree.load_model(path, name="Datamt_val_epoch{:d}".format(epoch))
    else:
        Datamt = PyTree.load_model(path, name="Datamt_test_epoch{:d}".format(epoch))

    Datamt_keys = list(Datamt.keys())
    for key in Datamt_keys:
        if 'case' in key:
            del Datamt[key]
    return Datamt


def load_data_exp(outFile_name, mode):
    if 'output_' not in outFile_name:
        outFile_name = "output_" + outFile_name
    HOME = os.getcwd()
    path = os.path.join(HOME, "output", outFile_name, "checkpoints", 'data_' + mode + '.hdf5')
    print("loading data")
    Data_Exp = pickle.load(open(path, 'rb'))
    return Data_Exp


def get_local_plot(ax1, Data_time, Datat, idx_list, case, clr=clr):
    i = 0
    l = len(Datat)
    for idx in idx_list:
        ax1.plot(Data_time[:l], Datat[:l, case, idx[0], idx[1]], clr[i],
                 label=str(case) + '_' + str(idx[0]) + '_' + str(idx[1]) + '_pred')
        i += 1
    return ax1


def get_local_plot_var(ax1, Data_time, Datat, Data_var, idx_list, case, clr=clr):
    i = 0
    l = len(Datat)
    for idx in idx_list:
        ax1.fill_between(Data_time[:l],
                         Datat[:l, case, idx[0], idx[1]] - std_ord * Data_var[:l, case, idx[0], idx[1]],
                         Datat[:l, case, idx[0], idx[1]] + std_ord * Data_var[:l, case, idx[0], idx[1]],
                         color=clr[i], alpha=.15)
        i += 1
    return ax1


def set_mpl_style(font_family="DejaVu", base_size=14, bold=True):
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": base_size, "axes.titlesize": base_size, "axes.labelsize": base_size,
        "xtick.labelsize": base_size, "ytick.labelsize": base_size, "legend.fontsize": base_size,
        "axes.labelweight": "bold" if bold else "normal",
        "axes.titleweight": "bold" if bold else "normal",
        "font.weight": "bold" if bold else "normal",
    })


def build_name_to_index(case_list):
    return {str(name): i for i, name in enumerate(list(case_list))}


def case_temperature(mu, case_idx):
    return int(mu["Temperature"][-1, case_idx, 0, 0])


def case_ramp_rate(mu, case_idx):
    return float(mu["ramp_rate"][-1, case_idx, 0, 0])


def group_indices_by_temperature(mu, case_indices):
    temp2idx = {}
    for idx in case_indices:
        T = case_temperature(mu, idx)
        temp2idx.setdefault(T, []).append(int(idx))
    return dict(sorted(temp2idx.items(), key=lambda kv: kv[0]))


def group_indices_by_ramp_rate(mu, case_indices):
    ramp2idx = {}
    for idx in case_indices:
        r = case_ramp_rate(mu, idx)
        ramp2idx.setdefault(r, []).append(int(idx))
    return dict(sorted(ramp2idx.items(), key=lambda kv: kv[0]))


def filter_case_indices(mu, case_indices, target_temp=None, target_ramp=None):
    out = []
    for idx in case_indices:
        ok = True
        if target_temp is not None: ok &= (case_temperature(mu, idx) == target_temp)
        if target_ramp is not None: ok &= np.isclose(case_ramp_rate(mu, idx), target_ramp)
        if ok: out.append(int(idx))
    return out


def aggregate_pred_at_point(mu, std, key, case_indices, ix=None, iz=0):
    arr_mu = np.array(mu[key][:, case_indices, :, :])
    arr_std = np.array(std[key][:, case_indices, :, :])
    nx = arr_mu.shape[2]
    if ix is None: ix = nx - 1
    ix = int(np.clip(ix, 0, nx - 1))
    iz = int(np.clip(iz, 0, arr_mu.shape[3] - 1))
    y_cases, s_cases = arr_mu[:, :, ix, iz], arr_std[:, :, ix, iz]
    y_mean = y_cases.mean(axis=1)
    between = y_cases - y_mean[:, None]
    y_std = np.sqrt(np.mean(s_cases**2 + between**2, axis=1))
    return np.array(mu["time"]).squeeze(), y_mean, y_std


def aggregate_pred_at_point_mean_only(mu, key, case_indices, ix=None, iz=0):
    """Like aggregate_pred_at_point but returns only the mean prediction (no std)."""
    arr_mu = np.array(mu[key][:, case_indices, :, :])
    nx = arr_mu.shape[2]
    if ix is None: ix = nx - 1
    ix = int(np.clip(ix, 0, nx - 1))
    iz = int(np.clip(iz, 0, arr_mu.shape[3] - 1))
    y_cases = arr_mu[:, :, ix, iz]
    y_mean = y_cases.mean(axis=1)
    return np.array(mu["time"]).squeeze(), y_mean


def scale_exp_series(arr, unit_conv):
    arr_np = np.array(arr)
    if arr_np.ndim == 2 and arr_np.shape[1] >= 2:
        arr_out = arr_np.copy()
        arr_out[:, 1] = arr_out[:, 1] * unit_conv
        return arr_out
    elif arr_np.ndim == 1: return arr_np * unit_conv
    elif arr_np.ndim == 0: return arr_np.item() * unit_conv
    else: return arr_np * unit_conv


def extract_error_values(err_data, n_expected=None):
    err_np = np.array(err_data)
    if err_np.ndim == 0:
        return np.array([err_np.item()]) if n_expected is None else np.full(n_expected, err_np.item())
    if err_np.ndim == 1:
        return np.full(n_expected, err_np[0]) if n_expected is not None and len(err_np) == 1 else err_np
    if err_np.ndim == 2 and err_np.shape[1] >= 2:
        vals = err_np[:, 1]
        return np.full(n_expected, vals[0]) if n_expected is not None and len(vals) == 1 else vals
    return err_np.reshape(-1)


def aggregate_exp_points(Data_Exp, case_list, case_indices, y_exp_key, err_key=None, time_unit_conv=1.0):
    all_t, all_y, all_err = [], [], []
    for idx in case_indices:
        case_name = str(case_list[int(idx)])
        if case_name not in Data_Exp or y_exp_key not in Data_Exp[case_name]:
            continue
        arr = np.array(Data_Exp[case_name][y_exp_key])
        if arr.size == 0:
            continue
        t_case, y_case = arr[:, 0] * time_unit_conv, arr[:, 1]
        all_t.append(t_case)
        all_y.append(y_case)
        if err_key is not None and err_key in Data_Exp[case_name]:
            err_case = extract_error_values(Data_Exp[case_name][err_key], n_expected=len(y_case)).astype(float)
            if len(err_case) == len(y_case):
                if len(err_case) > 0:
                    err_case[0] = 0.0
                all_err.append(err_case)
    if len(all_t) == 0:
        return None, None, None
    t, y = np.concatenate(all_t), np.concatenate(all_y)
    err = np.concatenate(all_err) if len(all_err) > 0 else None
    t_unique = np.unique(t)
    y_mean = np.array([y[t == tu].mean() for tu in t_unique])
    if err is not None and len(err) == len(t):
        err_mean = np.array([err[t == tu].mean() for tu in t_unique])
        if len(t_unique) > 0:
            err_mean[np.argmin(t_unique)] = 0.0
    else:
        err_mean = None
    return t_unique, y_mean, err_mean


def plot_group_aggregates(ax, mu, std, Data_Exp, case_list, key, y_exp_key, group2idx, group2color, groups,
                          time_unit_conv=1.0, ix=None, iz=0, skip_groups=None, lw=2.5, band_alpha=0.18,
                          marker="^", ms=7, mu_baseline=None, legend_formatter=None):
    skip_groups = set() if skip_groups is None else set(skip_groups)
    plotted_groups = []
    for g in groups:
        if g in skip_groups:
            continue
        idxs = group2idx.get(g, [])
        if len(idxs) == 0:
            continue

        # Pre-check whether any experimental data exists for this group/key
        err_key = "error_rho_t" if y_exp_key == "rho_t" else "error_grain_t"
        t_exp, y_exp, y_err = aggregate_exp_points(
            Data_Exp, case_list, idxs, y_exp_key=y_exp_key,
            err_key=err_key, time_unit_conv=time_unit_conv
        )
        if t_exp is None:
            continue  # No experimental data for this group+quantity → skip entirely

        c = group2color[g]
        plotted_groups.append(g)

        # PiNDiff prediction (solid line + uncertainty band)
        t, y_mean, y_std = aggregate_pred_at_point(mu, std, key, idxs, ix=ix, iz=iz)
        y_std = y_std * std_ord
        ax.plot(t, y_mean, lw=lw, color=c, linestyle='-')
        ax.fill_between(t, y_mean - y_std, y_mean + y_std, color=c, alpha=band_alpha, linewidth=0)

        # Baseline prediction (dashed line, no uncertainty)
        if mu_baseline is not None:
            t_bl, y_bl = aggregate_pred_at_point_mean_only(mu_baseline, key, idxs, ix=ix, iz=iz)
            ax.plot(t_bl, y_bl, lw=lw, color=c, linestyle='--')

        # Experimental data (markers with error bars)
        ax.errorbar(t_exp, y_exp, yerr=y_err, fmt=marker, ms=ms, color=c, linestyle="None",
                    capsize=3, elinewidth=1.2, markeredgewidth=1.0, zorder=10)

    # Per-subplot legend listing group labels (temperature or heating rate)
    if plotted_groups and legend_formatter is not None:
        handles = [Line2D([0], [0], color=group2color[g], lw=3,
                          label=legend_formatter(g)) for g in plotted_groups]
        ax.legend(handles=handles, loc='upper left', fontsize=12, frameon=True,
                  handlelength=1.5, borderpad=0.3, labelspacing=0.25)


def make_2x2_plot(group_train, group_test, group2color, legend_formatter, save_name,
                  fig_title=None, mu_baseline=None):
    fig, axes = plt.subplots(2, 2, figsize=(10, 10),
                             gridspec_kw={"wspace": 0.12, "hspace": 0.12},
                             sharey='row', sharex='col')
    if fig_title is not None:
        fig.suptitle(fig_title, fontsize=15, y=0.95)
    axes[0, 0].set_title("Training")
    axes[0, 1].set_title("Testing")
    axes[0, 0].set_ylabel("Density (% T.D.)")
    axes[1, 0].set_ylabel(r"Grain Size (nm)")
    for j in (0, 1):
        axes[1, j].set_xlabel("Time (Minutes)")
        
    subplot_labels = ["(A)", "(B)", "(C)", "(D)"]
    for i, ax in enumerate([axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]):
        ax.text(-0.01, 1.02, subplot_labels[i], transform=ax.transAxes, 
                fontsize=12, fontweight='bold', va='bottom', ha='right')

    ix, iz = None, 0
    train_groups = list(group_train.keys())
    test_groups = list(group_test.keys())
    plot_group_aggregates(axes[0, 0], mu, std, Data_Exp, case_list, "density", "rho_t",
                          group_train, group2color, train_groups, time_unit_conv, ix, iz,
                          mu_baseline=mu_baseline, legend_formatter=legend_formatter)
    plot_group_aggregates(axes[0, 1], mu, std, Data_Exp, case_list, "density", "rho_t",
                          group_test, group2color, test_groups, time_unit_conv, ix, iz,
                          mu_baseline=mu_baseline, legend_formatter=legend_formatter)
    plot_group_aggregates(axes[1, 0], mu, std, Data_Exp, case_list, "grain", "grain_t",
                          group_train, group2color, train_groups, time_unit_conv, ix, iz,
                          mu_baseline=mu_baseline, legend_formatter=legend_formatter)
    plot_group_aggregates(axes[1, 1], mu, std, Data_Exp, case_list, "grain", "grain_t",
                          group_test, group2color, test_groups, time_unit_conv, ix, iz,
                          mu_baseline=mu_baseline, legend_formatter=legend_formatter)

    # Shared bottom legend: marker/line type meanings only
    shared_handles = [
        Line2D([0], [0], color='black', marker='^', linestyle='None', ms=7,
               markeredgewidth=1.0, label='Experimental data'),
        Line2D([0], [0], color='black', lw=2.5, linestyle='-',
               label='PiNDiff prediction'),
        Line2D([0], [0], color='black', lw=2.5, linestyle='--',
               label='Baseline prediction'),
    ]
    fig.legend(handles=shared_handles, loc="lower center", ncol=3,
              bbox_to_anchor=(0.5, 0.00), frameon=True, fontsize=12)

    axes[0, 0].set_xlim(-0.1, 2.1)
    # axes[0, 0].set_ylim(48, 120)
    # axes[0, 1].set_ylim(48, 110)
    plt.savefig(f"output/{outFile_name}/plots/{save_name}", bbox_inches="tight", dpi=300)
    return fig, axes


# ── Load & transform data ─────────────────────────────────────────────────────

Datamt = load_model(outFile_name, epoch, train_test)
Data_Exp = load_data_exp(outFile_name, train_test)
cases_test, cases_train = Data_Exp['cases_test'], Data_Exp['cases_train']

# Load baseline model (same epoch, no uncertainty needed)
Datamt_baseline = load_model(baseline_outFile_name, 500, train_test)

Datamt["time"] *= time_unit_conv
Datamt["D_rho"] *= D_rho_unit_conv
Datamt["k_g"] *= k_g_unit_conv
Datamt["grain"] *= grain_unit_conv
Datamt["density"] *= density_unit_conv
Datamt["Temperature"] += temperature_unit_conv
Datamt["ramp_rate"] *= ramp_unit_conv

# Apply same unit conversions to baseline
Datamt_baseline["time"] *= time_unit_conv
Datamt_baseline["D_rho"] *= D_rho_unit_conv
Datamt_baseline["k_g"] *= k_g_unit_conv
Datamt_baseline["grain"] *= grain_unit_conv
Datamt_baseline["density"] *= density_unit_conv
Datamt_baseline["Temperature"] += temperature_unit_conv
Datamt_baseline["ramp_rate"] *= ramp_unit_conv

for case in Data_Exp['case_list']:
    if "rho_t" in Data_Exp[case]:
        Data_Exp[case]["rho_t"] = scale_exp_series(Data_Exp[case]["rho_t"], density_unit_conv)
    if "grain_t" in Data_Exp[case]:
        Data_Exp[case]["grain_t"] = scale_exp_series(Data_Exp[case]["grain_t"], grain_unit_conv)
        Data_Exp[case]["error_grain_t"] = scale_exp_series(Data_Exp[case]["error_grain_t"], grain_unit_conv)

mu = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), Datamt)
std = jax.tree_util.tree_map(lambda x: jnp.std(x, axis=0), Datamt)
mu_baseline = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), Datamt_baseline)

case_list = Data_Exp["case_list"]
name2idx = build_name_to_index(case_list)
train_indices = [name2idx[n] for n in cases_train if n in name2idx]
test_indices = [name2idx[n] for n in cases_test if n in name2idx]

missing_train = [n for n in cases_train if n not in name2idx]
missing_test = [n for n in cases_test if n not in name2idx]
if missing_train or missing_test:
    print("WARNING: some split case names were not found in Data_Exp['case_list']:")
    if missing_train: print("  missing train:", missing_train)
    if missing_test:  print("  missing test :", missing_test)

set_mpl_style(font_family="DejaVu", base_size=14, bold=False)
plt.close("all")


# ── Figure 1: varying max holding temperature at 3000°C/min ───────────────────

target_ramp = 50.0
train_idx_50 = filter_case_indices(mu, train_indices, target_ramp=target_ramp)
test_idx_50  = filter_case_indices(mu, test_indices,  target_ramp=target_ramp)
train_temp2idx_50 = group_indices_by_temperature(mu, train_idx_50)
test_temp2idx_50  = group_indices_by_temperature(mu, test_idx_50)
temps_50 = sorted(set(list(train_temp2idx_50.keys()) + list(test_temp2idx_50.keys())))
if len(temps_50) > len(clr):
    raise ValueError(f"Need >= {len(temps_50)} colors, but clr has {len(clr)}.")
temp2color_50 = {T: clr[i] for i, T in enumerate(temps_50)}
make_2x2_plot(train_temp2idx_50, test_temp2idx_50, temp2color_50,
              legend_formatter=lambda T: rf"T = {T}$^\circ$C",
              save_name=f"density_grain_2x2_ramp{int(target_ramp)}Cps.png",
              fig_title=r"Varying Max Holding Temperature at 3000$^\circ$C/min",
              mu_baseline=mu_baseline)


# ── Figure 2: varying heating rate at 1500°C ──────────────────────────────────

target_temp = 1500
train_idx_1500 = filter_case_indices(mu, train_indices, target_temp=target_temp)
test_idx_1500  = filter_case_indices(mu, test_indices,  target_temp=target_temp)
train_ramp2idx_1500 = group_indices_by_ramp_rate(mu, train_idx_1500)
test_ramp2idx_1500  = group_indices_by_ramp_rate(mu, test_idx_1500)
ramps_1500 = sorted(set(list(train_ramp2idx_1500.keys()) + list(test_ramp2idx_1500.keys())))
if len(ramps_1500) > len(clr):
    raise ValueError(f"Need >= {len(ramps_1500)} colors, but clr has {len(clr)}.")
ramp2color_1500 = {r: clr[i] for i, r in enumerate(ramps_1500)}
make_2x2_plot(train_ramp2idx_1500, test_ramp2idx_1500, ramp2color_1500,
              legend_formatter=lambda r: rf"{r * 60:g}$^\circ$C/min",
              save_name=f"density_grain_2x2_temp{target_temp}.png",
              fig_title=rf"Varying Heating Rate at {target_temp}$^\circ$C",
              mu_baseline=mu_baseline)

print("Plot finished!")