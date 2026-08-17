import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import jax
import jax.numpy as jnp

from utils.utils import PyTree

# ── Configuration ──────────────────────────────────────────────────────────────
outFile_name = "output_ND_81317"
baseline_outFile_name = "output_ND_81317_para"
epoch = 500
train_flag = 0
train_test = "train" if train_flag == 1 else ("val" if train_flag == 2 else "test")
std_ord = 3


time_unit_conv, D_rho_unit_conv, k_g_unit_conv = 1/60, 1e18, 1e27
# time_unit_conv, D_rho_unit_conv, k_g_unit_conv = 1/60, 1e5, 1e15
grain_unit_conv, density_unit_conv, temperature_unit_conv, ramp_unit_conv = 1e9, 100, -273, 1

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

def set_mpl_style(font_family="DejaVu", base_size=18, bold=False):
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

# ── Load & transform data ─────────────────────────────────────────────────────
Datamt = load_model(outFile_name, epoch, train_test)
Data_Exp = load_data_exp(outFile_name, train_test)
Datamt_baseline = load_model(baseline_outFile_name, epoch, train_test)

Datamt["time"] *= time_unit_conv
Datamt["D_rho"] *= D_rho_unit_conv
Datamt["k_g"] *= k_g_unit_conv
Datamt["grain"] *= grain_unit_conv
Datamt["density"] *= density_unit_conv
Datamt["Temperature"] += temperature_unit_conv
Datamt["ramp_rate"] *= ramp_unit_conv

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
# get all case indices available in data
all_indices = [name2idx[n] for n in case_list if n in name2idx]

set_mpl_style(font_family="DejaVu", base_size=14, bold=False)
plt.close("all")

# ── 1500°C, 50°C/s Case Plotting ──────────────────────────────────────────────
target_temp = 1500
target_ramp = 50.0

idxs = filter_case_indices(mu, all_indices, target_temp=target_temp, target_ramp=target_ramp)

if not idxs:
    print(f"No data found for T={target_temp} and ramp={target_ramp}")
    exit(1)

fig, axes = plt.subplots(2, 3, figsize=(15, 9))#, gridspec_kw={"wspace": 0.3, "hspace": 0.25})

for j in range(3):
    axes[0, j].set_xlabel("Time (Minutes)")
    axes[1, j].set_xlabel("Time (Minutes)")
axes[0, 0].set_ylabel("Density (% T.D.)")
axes[0, 1].set_ylabel(r"Grain Size (nm)")
axes[0, 2].set_ylabel("Correction Factor")

axes[1, 0].set_ylabel(r"$D_{\rho}$ (nm$^2$ s$^{-1}$)")
axes[1, 1].set_ylabel(r"$k_G$ (nm$^3$ s$^{-1}$)")
axes[1, 2].set_ylabel(r"$\Gamma$")

color_D = "#4C9ED9"
color_K = "#E67E22"
color_SIF = "#2AA198"
color_main = "black"
color_exp = '#F08080'
# 1. Density
t, y_mean, y_std = aggregate_pred_at_point(mu, std, "density", idxs)
y_std = y_std * std_ord
t_bl, y_bl = aggregate_pred_at_point_mean_only(mu_baseline, "density", idxs)
t_exp, y_exp, y_err = aggregate_exp_points(Data_Exp, case_list, idxs, "rho_t", "error_rho_t", time_unit_conv)

axes[0,0].plot(t, y_mean, color=color_main, lw=2.5, linestyle='-', label="PiNDiff")
axes[0,0].fill_between(t, y_mean - y_std, y_mean + y_std, color=color_main, alpha=0.18, linewidth=0)
axes[0,0].plot(t_bl, y_bl, color=color_main, lw=2.5, linestyle='--', label="Baseline")
if t_exp is not None:
    axes[0,0].errorbar(t_exp, y_exp, yerr=y_err, fmt='^', ms=12, color=color_exp, linestyle="None", capsize=3, label="Exp")

# 2. Grain Size
t, y_mean, y_std = aggregate_pred_at_point(mu, std, "grain", idxs)
y_std = y_std * std_ord
t_bl, y_bl = aggregate_pred_at_point_mean_only(mu_baseline, "grain", idxs)
t_exp, y_exp, y_err = aggregate_exp_points(Data_Exp, case_list, idxs, "grain_t", "error_grain_t", time_unit_conv)

axes[0,1].plot(t, y_mean, color=color_main, lw=2.5, linestyle='-', label="PiNDiff")
axes[0,1].fill_between(t, y_mean - y_std, y_mean + y_std, color=color_main, alpha=0.18, linewidth=0)
axes[0,1].plot(t_bl, y_bl, color=color_main, lw=2.5, linestyle='--', label="Baseline")
if t_exp is not None:
    axes[0,1].errorbar(t_exp, y_exp, yerr=y_err, fmt='^', ms=12, color=color_exp, linestyle="None", capsize=3, label="Exp")

# Helper to avoid division by zero or extremely small values when computing ratio
def safe_ratio(num, den):
    mask = np.abs(den) > 1e-12
    ratio = np.ones_like(num)
    ratio[mask] = num[mask] / den[mask]
    return ratio

# Bottom row
# D_rho
t, y_mean, y_std = aggregate_pred_at_point(mu, std, "D_rho", idxs)
y_std = y_std * std_ord
t_bl, y_bl = aggregate_pred_at_point_mean_only(mu_baseline, "D_rho", idxs)
ratio_D = safe_ratio(y_mean, y_bl)

axes[1,0].plot(t, y_mean, color=color_D, lw=2.5, linestyle='-', label="PiNDiff")
axes[1,0].fill_between(t, y_mean - y_std, y_mean + y_std, color=color_D, alpha=0.18, linewidth=0)
axes[1,0].plot(t_bl, y_bl, color=color_D, lw=2.5, linestyle='--', label="Baseline")

# K_G
t, y_mean, y_std = aggregate_pred_at_point(mu, std, "k_g", idxs)
y_std = y_std * std_ord
t_bl, y_bl = aggregate_pred_at_point_mean_only(mu_baseline, "k_g", idxs)
ratio_K = safe_ratio(y_mean, y_bl)

axes[1,1].plot(t, y_mean, color=color_K, lw=2.5, linestyle='-', label="PiNDiff")
axes[1,1].fill_between(t, y_mean - y_std, y_mean + y_std, color=color_K, alpha=0.18, linewidth=0)
axes[1,1].plot(t_bl, y_bl, color=color_K, lw=2.5, linestyle='--', label="Baseline")

# SIF
t, y_mean, y_std = aggregate_pred_at_point(mu, std, "SIF", idxs)
y_std = y_std * std_ord
t_bl, y_bl = aggregate_pred_at_point_mean_only(mu_baseline, "SIF", idxs)
ratio_SIF = safe_ratio(y_mean, y_bl)

axes[1,2].plot(t, y_mean, color=color_SIF, lw=2.5, linestyle='-', label="PiNDiff")
axes[1,2].fill_between(t, y_mean - y_std, y_mean + y_std, color=color_SIF, alpha=0.18, linewidth=0)
axes[1,2].plot(t_bl, y_bl, color=color_SIF, lw=2.5, linestyle='--', label="Baseline")

# 3. Correction Factor
axes[0,2].semilogy(t, ratio_D, color=color_D, lw=2.5, linestyle='-', label=r"$D_{\rho}$ Ratio")
axes[0,2].semilogy(t, ratio_K, color=color_K, lw=2.5, linestyle='-', label=r"$K_G$ Ratio")
axes[0,2].semilogy(t, ratio_SIF, color=color_SIF, lw=2.5, linestyle='-', label="SIF Ratio")
axes[0,2].legend(loc="best", fontsize=12, frameon=True)

# Add subplot labels (A) - (F)
subplot_labels = ["(A)", "(B)", "(C)", "(D)", "(E)", "(F)"]
for i, ax in enumerate(axes.flat):
    ax.text(-0.03, 1.04, subplot_labels[i], transform=ax.transAxes, 
            fontsize=14, fontweight='bold', va='bottom', ha='right')

# Shared bottom legend for line styles
shared_handles = [
    Line2D([0], [0], color='black', marker='^', linestyle='None', ms=7, markeredgewidth=1.0, label='Experimental data'),
    Line2D([0], [0], color='black', lw=2.5, linestyle='-', label='PiNDiff prediction'),
    Line2D([0], [0], color='black', lw=2.5, linestyle='--', label='Baseline prediction'),
]
fig.legend(handles=shared_handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05), frameon=True, fontsize=14)

fig.suptitle(rf"Baseline vs PiNDiff Predictions ({target_temp}$^\circ$C, {int(target_ramp*60)}$^\circ$C/min)", fontsize=18)
plt.tight_layout()

save_name = f"corr_factor_2x3_temp{target_temp}_ramp{target_ramp}.png"
plt.savefig(f"output/{outFile_name}/plots/{save_name}", bbox_inches="tight", dpi=300)
print(f"Plot saved to output/{outFile_name}/plots/{save_name}")