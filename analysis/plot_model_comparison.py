"""Table 4 and Figs. 9-11: Sinter-PiNDiff against the MLP, ResNet and classical (Arrhenius fit) baselines on the test
conditions of each material system.

Metric, per test condition c and quantity (density, grain size), from the ensemble-mean prediction (each member's
rollout linearly interpolated in time at the observations, then averaged over the members; t = 0 excluded):
    e_c = 100 * sqrt( sum_i (pred_i - obs_i)^2 / sum_i obs_i^2 )   [%]  (= sqrt of c's term in the training loss)
  trajectory error E: all t > 0 observations of c;  end-of-hold error E_end: c's last two t > 0 observations
  (one if it has one). Table entry: mean of e_c over the test conditions that have the quantity;
  +- = sd (ddof 1) over the members of the same metric computed from each member's own prediction.

Reads, for each model and material in RUNS (<runs>/output_<Model>_table4/<mat>, <runs> = trained_models/ or
$SINTER_RUNS, see runs_root.py; each run is checked to contain the material's figure condition): checkpoints/Datamt_test_epoch<N>_pytree.hdf5 (test-mode rollout of all conditions, the
latest N) and checkpoints/data_test.hdf5 (observations and train/test split).
Writes to paper_plot/:
  pindiff_baseline_comparison_table.png, pindiff_baseline_comparison_table.tex   Table 4 (image and LaTeX tabular)
  model_comparison_MgO.png, model_comparison_Al_ZnO.png, model_comparison_CaO_ThO2.png   Figs. 9-11: density and
      grain size vs time at one test condition per material, ensemble mean +- 3 sd, with the E and E_end of that
      condition
Prints the runs used, the Table 4 values (ensemble mean; member mean +- sd) and the number of lowest entries per model.

ablation.py, calculate_coverage.py, g0_sensitivity_eval.py and tho2_extrapolation_eval.py import this module (as MC)
for RUNS, SYSTEMS, the loaders and the metric (condition_errors, compute_metrics).

usage: python analysis/plot_model_comparison.py [--list]
  --list: only print the runs and test epochs that would be used
"""
import argparse
import os
import pickle
import re

os.environ.setdefault("JAX_PLATFORMS", "cpu")   # the rollout pickles hold JAX arrays; reading them needs no GPU

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox

from runs_root import RUNS_ROOT

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PAPER_PLOT_DIR = os.path.join(ROOT, "paper_plot")

# -----------------------------------------------------------------------------
# Figure settings
# -----------------------------------------------------------------------------
FONT_SIZE = 14.0           # tick labels, y-axis labels, legend
TITLE_SIZE = 16.0          # column titles, time-axis label
METRIC_TEXT_SIZE = 13      # E and E_end in the lower-right corner of each panel
TABLE_FONT_SIZE = 10       # Table 4 image
UNCERTAINTY_MULTIPLIER = 3.0

DENSITY_COLOR = "#3B82C4"
GRAIN_COLOR = "#D96B66"
DATA_COLOR = "#202020"
BAND_ALPHA = 0.12   # figure bands: +/- UNCERTAINTY_MULTIPLIER sd over the members

SYSTEMS = [   # table blocks / figures, in this order; "mat" is the ExpData_name of the material's runs
    {
        "mat": "Gupta",
        "case": "case_MgO_1600",   # test condition of the figure = the shaded cell of Fig. 3 (rule in data_table.py)
        "dataset_name": "MgO",
        "condition": "1600 $^\\circ$C",
        "fig": "model_comparison_MgO.png",
    },
    {
        "mat": "Han",
        "case": "case_0p60Al_1200",
        "dataset_name": "Al-doped ZnO",
        "condition": "0.60 mol% Al, 1200 $^\\circ$C",
        "fig": "model_comparison_Al_ZnO.png",
    },
    {
        "mat": "Laha",
        "case": "case_8p80CaO_1550",
        "dataset_name": "CaO-doped ThO$_2$",
        "condition": "8.8 mol% CaO, 1550 $^\\circ$C",
        "fig": "model_comparison_CaO_ThO2.png",
    },
]

# -----------------------------------------------------------------------------
# Runs: one run folder per model and material
# -----------------------------------------------------------------------------
# Table rows / figure columns in this order. Keep PiNDiff last: the figure y-limits follow the last column.
MODEL_ORDER = ["MLP", "ResNet", "Classical", "PiNDiff"]
MODEL_LABEL = {
    "MLP": "MLP",                              # inputs (t, T, x, rho0, G0)
    "ResNet": "ResNet",                        # inputs (T, x, rho, G)
    "Classical": "Classical\n(Arrhenius fit)",  # table: plain "Classical"
    "PiNDiff": "Sinter-PiNDiff\n(This work)",
}
# {model: {material: run folder under RUNS_ROOT}}. Networks: 5 members (seed 600). Classical: the test mode keeps the
# restarts within 1 % of the best final training loss.
RUNS = {model: {mat: f"output_{model}_table4/{mat}" for mat in ("Gupta", "Han", "Laha")}
        for model in ("MLP", "ResNet", "Classical", "PiNDiff")}

COLUMNS = ["E_rho", "E_g", "E_rho_end", "E_g_end"]   # Table 4 columns, in order
COLUMN_LABEL = {"E_rho": r"$E_{\rho}$", "E_g": r"$E_{G}$", "E_rho_end": r"$E_{\rho,\mathrm{end}}$",
                "E_g_end": r"$E_{G,\mathrm{end}}$"}
N_END = 2      # end-of-hold error: the condition's last N_END t > 0 observations
DECIMALS = 1   # Table 4 entries

PROPERTY_INFO = {   # observation key in data_test.hdf5, field of the rollout
    "density": {"exp_key": "rho_t", "pred_key": "density"},
    "grain": {"exp_key": "grain_t", "pred_key": "grain"},
}

_TEST_PYTREE_RE = re.compile(r"^Datamt_test_epoch(\d+)_pytree\.hdf5$")


# -----------------------------------------------------------------------------
# Loading
# -----------------------------------------------------------------------------
def run_epoch(run):
    """Epoch N of the latest test-mode rollout <RUNS_ROOT>/<run>/checkpoints/Datamt_test_epoch<N>_pytree.hdf5;
    FileNotFoundError if the run has none."""
    ckpt = os.path.join(RUNS_ROOT, run, "checkpoints")
    epochs = [int(m.group(1)) for m in map(_TEST_PYTREE_RE.match, os.listdir(ckpt)) if m] if os.path.isdir(ckpt) else []
    if not epochs:
        raise FileNotFoundError(f"{ckpt}: no test-mode rollout Datamt_test_epoch<N>_pytree.hdf5 (runs folder "
                                f"{RUNS_ROOT}; set SINTER_RUNS to use another one, see analysis/runs_root.py)")
    return max(epochs)


def resolve_runs(spec):
    """{model: {material: (run folder under RUNS_ROOT, test epoch)}}, models in MODEL_ORDER.

    spec: {model: {material: run folder under RUNS_ROOT}} with exactly the SYSTEMS materials for every model. Each run
    must have a test-mode rollout, and its data_test.hdf5 must contain the material's figure condition (SYSTEMS 'case'),
    which catches a run listed under the wrong material.
    """
    mats = [system["mat"] for system in SYSTEMS]
    unknown = [model for model in spec if model not in MODEL_ORDER]
    if unknown:
        raise ValueError(f"unknown model(s) {unknown}; expected some of {MODEL_ORDER}")
    runs = {}
    for model in (m for m in MODEL_ORDER if m in spec):
        if sorted(spec[model]) != sorted(mats):
            raise ValueError(f"{model}: needs exactly one run for each of {mats}, got {sorted(spec[model])}")
        for system in SYSTEMS:
            run = spec[model][system["mat"]]
            epoch = run_epoch(run)
            cases = load_data(run)["case_list"]
            if system["case"] not in cases:
                raise ValueError(f"{model}: {run} has no {system['case']!r}, so it is not a {system['dataset_name']} "
                                 f"run; its conditions: {cases}")
            runs.setdefault(model, {})[system["mat"]] = (run, epoch)
    if not runs:
        raise ValueError("no runs given")
    return runs


def load_rollout(run, epoch):
    """Test-mode rollout of a run: {field: array [member, time, ...]} for all conditions (order of data_test.hdf5
    'case_list')."""
    with open(os.path.join(RUNS_ROOT, run, "checkpoints", f"Datamt_test_epoch{epoch:d}_pytree.hdf5"), "rb") as file:
        return pickle.load(file)


def load_data(run):
    """Observations and train/test split of a run (checkpoints/data_test.hdf5)."""
    with open(os.path.join(RUNS_ROOT, run, "checkpoints", "data_test.hdf5"), "rb") as file:
        return pickle.load(file)


def load_selected_case(run, epoch, case_name):
    """Ensemble mean and sd (ddof 0) of density [% T.D.] and grain size [um] vs time [min] for one condition of a run's
    test-mode rollout, with that condition's observations (t = 0 row included)."""
    datamt = load_rollout(run, epoch)
    data_exp = load_data(run)
    if case_name not in data_exp["case_list"]:
        raise ValueError(f"{case_name!r} was not found in {run!r}. Available cases: {data_exp['case_list']}")
    case_idx = data_exp["case_list"].index(case_name)
    density, grain = np.asarray(datamt["density"]), np.asarray(datamt["grain"])
    rho_obs, grain_obs = np.asarray(data_exp[case_name]["rho_t"]), np.asarray(data_exp[case_name]["grain_t"])
    return {
        "time": np.asarray(datamt["time"]).mean(axis=0) / 60.0,
        "rho_mean": density.mean(axis=0)[:, case_idx, 0, 0] * 100.0,
        "rho_std": density.std(axis=0)[:, case_idx, 0, 0] * 100.0,
        "rho_t_exp": rho_obs[:, 0] / 60.0,
        "rho_exp": rho_obs[:, 1] * 100.0,
        "grain_mean": grain.mean(axis=0)[:, case_idx, 0, 0] * 1.0e6,
        "grain_std": grain.std(axis=0)[:, case_idx, 0, 0] * 1.0e6,
        "grain_t_exp": grain_obs[:, 0] / 60.0,
        "grain_exp": grain_obs[:, 1] * 1.0e6,
    }


# -----------------------------------------------------------------------------
# Metric
# -----------------------------------------------------------------------------
def get_experimental_points(data_exp, case_name, property_name):
    """Observations (time [s], value in SI units: fraction, m) of one condition at t > 0, sorted by time."""
    case = data_exp[case_name]
    exp_key = PROPERTY_INFO[property_name]["exp_key"]
    if exp_key not in case:
        return np.empty((0, 2), dtype=float)
    rows = np.asarray(case[exp_key], dtype=float)[:, :2]
    rows = rows[(rows[:, 0] > 0.0) & (rows[:, 1] > 0.0)]
    return rows[np.argsort(rows[:, 0], kind="stable")]


def extract_predictions(ensemble, data_exp, case_name, property_name):
    """(observations (n,), member predictions (members, n)) at the t > 0 observations of one condition, each member's
    rollout linearly interpolated in time; SI units. Empty arrays if the condition has no such observation."""
    case_index = list(data_exp["case_list"]).index(case_name)
    time_minutes = np.asarray(ensemble["time"])[0] / 60.0
    pred_case = np.asarray(ensemble[PROPERTY_INFO[property_name]["pred_key"]])[:, :, case_index, ...]
    n_members, n_times = pred_case.shape[0], pred_case.shape[1]
    pred_case_mean = pred_case.reshape(n_members, n_times, -1).mean(axis=-1)   # mean over the (identical) grid cells

    rows = get_experimental_points(data_exp, case_name, property_name)
    if len(rows) == 0:
        return np.array([]), np.array([])
    # prediction at the observation time: linear interpolation in time, as in the training loss
    pred_values = [np.array([np.interp(time_seconds / 60.0, time_minutes, p) for p in pred_case_mean])
                   for time_seconds, _ in rows]
    return np.asarray(rows[:, 1], dtype=float), np.asarray(pred_values, dtype=float).T


def member_mean_sd(values):
    """Mean and sd (ddof 1) over the members; sd = nan for one member."""
    if len(values) == 1:
        return values[0], np.nan
    return np.mean(values), np.std(values, ddof=1)


def relative_error(pred, obs):
    """e_c [%] for each row of pred (rows x observations) against obs (observations)."""
    return 100.0 * np.sqrt(np.sum((pred - obs) ** 2, axis=1) / np.sum(obs ** 2))


def condition_errors(ens, data_exp, case_list):
    """{column: {case: e_c}} over the cases of case_list that have the column's quantity; e_c is an array with one entry
    per member and a last entry for the ensemble-mean prediction (member predictions averaged at the observations)."""
    out = {column: {} for column in COLUMNS}
    for case_name in case_list:
        for prop, q in (("density", "rho"), ("grain", "g")):
            obs, pred = extract_predictions(ens, data_exp, case_name, prop)
            if len(obs) == 0:
                continue
            pred = np.vstack([pred, pred.mean(axis=0, keepdims=True)])
            out[f"E_{q}"][case_name] = relative_error(pred, obs)
            out[f"E_{q}_end"][case_name] = relative_error(pred[:, -N_END:], obs[-N_END:])
    return out


def compute_metrics(run, epoch, target_case=None):
    """Table 4 metrics of a run over its test conditions, or over one condition (target_case).

    <column>: the ensemble-mean prediction's mean of e_c over the conditions (nan if none has the quantity);
    <column>_member_mean / _member_sd: mean and sd over the members of the same metric per member."""
    ens = load_rollout(run, epoch)
    exp_test = load_data(run)
    case_list = [target_case] if target_case is not None else list(exp_test["cases_test"])
    errors = condition_errors(ens, exp_test, case_list)
    out = {"n_members": int(np.asarray(ens["density"]).shape[0])}
    for column in COLUMNS:
        e = np.array(list(errors[column].values()))   # conditions x (members + 1)
        if len(e) == 0:
            out[column], out[f"{column}_member_mean"], out[f"{column}_member_sd"] = np.nan, np.nan, np.nan
            continue
        agg = e.mean(axis=0)
        out[column] = float(agg[-1])
        out[f"{column}_member_mean"], out[f"{column}_member_sd"] = member_mean_sd(agg[:-1])
    return out


# -----------------------------------------------------------------------------
# Figs. 9-11
# -----------------------------------------------------------------------------
def style_axis(ax):
    ax.tick_params(direction="out", length=3.0, width=0.8, labelsize=FONT_SIZE)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("#4A4A4A")
    ax.set_facecolor("white")
    ax.grid(False)


def plot_prediction(ax, result, quantity, color, x_limit, metrics):
    """Observations, ensemble mean and +-UNCERTAINTY_MULTIPLIER sd band of one quantity ('rho' or 'grain'); E and E_end
    of this condition in the lower-right corner."""
    ax.scatter(result[f"{quantity}_t_exp"], result[f"{quantity}_exp"], s=36, facecolors="white", edgecolors=DATA_COLOR,
               linewidths=1.2, zorder=6)

    plot_mask = result["time"] <= x_limit
    time = result["time"][plot_mask]
    mean = result[f"{quantity}_mean"][plot_mask]
    sigma = result[f"{quantity}_std"][plot_mask]
    ax.fill_between(time, mean - UNCERTAINTY_MULTIPLIER * sigma, mean + UNCERTAINTY_MULTIPLIER * sigma, color=color,
                    alpha=BAND_ALPHA, linewidth=0, zorder=1)
    ax.plot(time, mean, color=color, linewidth=1.8, zorder=4)

    ax.set_xlim(-0.035 * x_limit, x_limit)
    style_axis(ax)

    q = "rho" if quantity == "rho" else "g"
    ax.text(0.95, 0.05, f"$E$: {metrics[f'E_{q}']:.1f}%\n$E_\\mathrm{{end}}$: {metrics[f'E_{q}_end']:.1f}%",
            transform=ax.transAxes, fontsize=METRIC_TEXT_SIZE, verticalalignment="bottom",
            horizontalalignment="right", bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=2.0))


def y_limits(result, quantity, x_limit):
    """y-range of one figure row: the ensemble mean +- UNCERTAINTY_MULTIPLIER sd band (up to x_limit) and the
    observations, padded by 15 % of the range on each side."""
    plot_mask = result["time"] <= x_limit
    mean = result[f"{quantity}_mean"][plot_mask]
    sigma = result[f"{quantity}_std"][plot_mask]
    lowest = min(np.min(mean - UNCERTAINTY_MULTIPLIER * sigma), np.min(result[f"{quantity}_exp"]))
    highest = max(np.max(mean + UNCERTAINTY_MULTIPLIER * sigma), np.max(result[f"{quantity}_exp"]))
    padding = (highest - lowest) * 0.15
    if padding == 0:
        padding = 0.1
    return lowest - padding, highest + padding


def draw_figure(labels, results, metrics_case, png_path):
    """One of Figs. 9-11: density (top) and grain size (bottom) vs time at the material's figure condition, one column
    per model; the y-axis of each row spans the last column's (Sinter-PiNDiff) band and the observations."""
    n_cols = len(labels)
    fig, axes = plt.subplots(nrows=2, ncols=n_cols, figsize=(3.5 * n_cols, 6.0),
                             gridspec_kw={"wspace": 0.08, "hspace": 0.3}, facecolor="white", sharey="row",
                             squeeze=False)
    rho_x_limit = 1.06 * max(np.max(item["rho_t_exp"]) for item in results)
    grain_x_limit = 1.06 * max(np.max(item["grain_t_exp"]) for item in results)

    for model_idx, label in enumerate(labels):
        ax_rho, ax_grain = axes[0, model_idx], axes[1, model_idx]
        ax_rho.set_title(label, fontsize=TITLE_SIZE, pad=20)
        plot_prediction(ax_rho, results[model_idx], "rho", DENSITY_COLOR, rho_x_limit, metrics_case[model_idx])
        plot_prediction(ax_grain, results[model_idx], "grain", GRAIN_COLOR, grain_x_limit, metrics_case[model_idx])
        if model_idx > 0:
            ax_rho.tick_params(labelleft=False)
            ax_grain.tick_params(labelleft=False)
        else:
            ax_rho.set_ylabel("Density, % T.D.", fontsize=FONT_SIZE)
            ax_grain.set_ylabel(r"Grain size, $\mu$m", fontsize=FONT_SIZE)
        if model_idx == (n_cols - 1) // 2:
            ax_rho.set_xlabel("Time, Min", fontsize=TITLE_SIZE)
            ax_grain.set_xlabel("Time, Min", fontsize=TITLE_SIZE)
            if n_cols % 2 == 0:   # even number of columns: centre on the gap between the middle two (wspace 0.08)
                ax_rho.xaxis.label.set_x(1.04)
                ax_grain.xaxis.label.set_x(1.04)

    axes[0, 0].set_ylim(*y_limits(results[-1], "rho", rho_x_limit))
    grain_low, grain_high = y_limits(results[-1], "grain", grain_x_limit)
    axes[1, 0].set_ylim(max(0, grain_low), grain_high)

    test_data_handle = mlines.Line2D([], [], color=DATA_COLOR, marker="o", linestyle="None", markersize=6.0,
                                     markerfacecolor="white", markeredgewidth=1.2, label="Testing data")
    mean_handle = mlines.Line2D([], [], color="#303030", linewidth=1.8, label="Model prediction")
    uncertainty_handle = mpatches.Patch(facecolor="#808080", edgecolor="none", alpha=BAND_ALPHA,
                                        label=r"Ensemble disagreement ($\pm3\sigma$)")
    fig.legend(handles=[test_data_handle, mean_handle, uncertainty_handle], loc="lower center",
               bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=FONT_SIZE, columnspacing=1.5, handlelength=2.0)
    fig.savefig(png_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote", png_path)


# -----------------------------------------------------------------------------
# Table 4
# -----------------------------------------------------------------------------
def draw_table(table_results, png_path):
    """Table 4 as an image from rows {"Material system", "Model", <column>, <column>_member_sd}: ensemble-mean value
    +- member sd, lowest value per material and column in bold. Rows follow SYSTEMS."""
    fig, ax = plt.subplots(figsize=(8.5, 3.5))
    ax.axis('off')

    def text(x, y, s, ha):
        ax.text(x, y, s, ha=ha, va='center', transform=ax.transAxes, fontsize=TABLE_FONT_SIZE)

    def rule(y, lw):
        ax.plot([0, 1.07], [y, y], color='black', lw=lw, transform=ax.transAxes, clip_on=False)

    cols_x = [0.0, 0.18, 0.40, 0.60, 0.80, 1.00]
    y_top = 1.06
    y_head1 = 0.98
    y_head2 = 0.87
    y_bot = 0.78
    row_h = 0.12   # room for the two-line model name "Sinter-PiNDiff (This work)"
    block_gap = 0.05

    rule(y_top, 1.5)
    text(cols_x[0], (y_head1 + y_head2) / 2, "Material\nsystem", 'left')
    text(cols_x[1], (y_head1 + y_head2) / 2, "Model", 'left')
    text((cols_x[2] + cols_x[3]) / 2, y_head1, "Trajectory error", 'center')
    text((cols_x[4] + cols_x[5]) / 2, y_head1, "End-of-hold error", 'center')
    for x, column in zip(cols_x[2:], COLUMNS):
        text(x, y_head2, COLUMN_LABEL[column] + "\n(%)", 'center')
    rule(y_bot, 1.0)

    y = y_bot - row_h + 0.02
    systems = [s for s in SYSTEMS if any(r["Material system"] == s["dataset_name"] for r in table_results)]
    for ds_idx, system in enumerate(systems):
        d_name = system["dataset_name"]
        subset = [r for r in table_results if r["Material system"] == d_name]
        best_vals = {}
        for column in COLUMNS:
            valid_means = [r[column] for r in subset if not np.isnan(r[column])]
            best_vals[column] = min(valid_means) if valid_means else np.nan

        # material name, vertically centred on its block of model rows
        disp_name = d_name.replace(" ", "\n") if d_name == "CaO-doped ThO$_2$" else d_name
        text(cols_x[0], y - (len(subset) - 1) / 2 * row_h, disp_name, 'left')
        for row in subset:
            text(cols_x[1], y, row["Model"], 'left')
            for j, column in enumerate(COLUMNS):
                # ensemble-mean prediction +/- sd of the same metric over the individual members
                mean_v = row[column]
                std_v = row[f"{column}_member_sd"]
                is_best = not np.isnan(mean_v) and mean_v == best_vals[column]
                x_pos = cols_x[j + 2]
                if np.isnan(mean_v):
                    text(x_pos, y, "--", 'center')
                elif np.isnan(std_v):
                    mean_str = f"{mean_v:.{DECIMALS}f}"
                    text(x_pos, y, r"$\mathbf{" + mean_str + "}$" if is_best else mean_str, 'center')
                else:
                    mean_str = f"{mean_v:.{DECIMALS}f}"
                    std_str = f"{std_v:.{DECIMALS}f}"
                    pm_str = r"$\pm$"
                    if is_best:
                        mean_str = r"$\mathbf{" + mean_str + "}$"
                        std_str = r"$\mathbf{" + std_str + "}$"
                        pm_str = r"$\mathbf{\pm}$"
                    text(x_pos - 0.015, y, mean_str, 'right')
                    text(x_pos, y, pm_str, 'center')
                    text(x_pos + 0.015, y, std_str, 'left')
            y -= row_h

        y -= block_gap / 2
        if ds_idx < len(systems) - 1:
            rule(y + row_h / 2, 0.5)
            y -= block_gap / 2
    rule(y + row_h / 2, 1.5)

    # Crop to the drawn text and rules ('tight' would also keep the whole invisible axes box, i.e. blank space below a
    # table with fewer rows than it fills)
    fig.set_dpi(300)
    renderer = fig.canvas.get_renderer()
    content = Bbox.union([artist.get_window_extent(renderer) for artist in ax.texts + ax.lines])
    plt.savefig(png_path, dpi=300, bbox_inches=content.transformed(fig.dpi_scale_trans.inverted()).padded(0.1))
    plt.close(fig)
    print("wrote", png_path)


TEX_MODEL = {"Sinter-PiNDiff (This work)": "Sinter-PiNDiff"}   # table model names that differ from the PNG table


def write_tex(table_results, path):
    """Table 4 as a LaTeX tabular (the caption lives in the manuscript): ensemble-mean error +- member sd, one decimal;
    bold = lowest unrounded ensemble-mean value per material and column, as in the PNG table."""
    lines = []
    for k, system in enumerate(SYSTEMS):
        block = [r for r in table_results if r["Material system"] == system["dataset_name"]]
        best = {c: min(r[c] for r in block) for c in COLUMNS}
        if k:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{system['dataset_name']}}}}} \\")
        for r in block:
            cells = []
            for c in COLUMNS:
                sd = r[c + '_member_sd']   # nan for a single member (Classical keeping one start)
                txt = f"{r[c]:.{DECIMALS}f}" + (f" \\pm {sd:.{DECIMALS}f}" if np.isfinite(sd) else "")
                cells.append(rf"$\mathbf{{{txt}}}$" if r[c] == best[c] else f"${txt}$")
            name = r["Model"].replace("\n", " ")
            lines.append(rf"\quad {TEX_MODEL.get(name, name)} & " + " & ".join(cells) + r" \\")
    tex = r"""% Generated by analysis/plot_model_comparison.py.
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.15}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccc@{}}
\toprule
& \multicolumn{2}{c}{\textbf{Trajectory error}}
& \multicolumn{2}{c}{\textbf{End-of-hold error}} \\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
\textbf{Model}
& $E_\rho$ (\%)
& $E_G$ (\%)
& $E_{\rho,\mathrm{end}}$ (\%)
& $E_{G,\mathrm{end}}$ (\%) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
"""
    with open(path, "w") as f:
        f.write(tex)
    print("wrote", path)


def print_table(table_results):
    """Table 4 values and the number of lowest (best) entries per model."""
    print("ensemble-mean prediction (members: mean +- sd of the per-member metric)")
    for r in table_results:
        print(f"{r['Material system'].replace('$_2$', '2'):14s} {r['Model'].replace(chr(10), ' '):30s} " + " | ".join(
            f"{k} {r[k]:5.1f} ({r[k + '_member_mean']:5.1f} +- {r[k + '_member_sd']:4.1f})" for k in COLUMNS)
              + f" | n={r['n_members']}")
    wins = {r["Model"]: 0 for r in table_results}
    for system in SYSTEMS:
        subset = [r for r in table_results if r["Material system"] == system["dataset_name"]]
        for column in COLUMNS:
            wins[min(subset, key=lambda r: r[column])["Model"]] += 1
    print(f"best (lowest) entries of {len(SYSTEMS) * len(COLUMNS)}: "
          + ", ".join(f"{m.replace(chr(10), ' ')} {n}" for m, n in wins.items()))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Table 4 and Figs. 9-11 from the runs listed in RUNS.")
    parser.add_argument("--list", action="store_true", help="only print the runs and test epochs that would be used")
    args = parser.parse_args(argv)

    runs = resolve_runs(RUNS)
    print(f"Runs (model, material: folder under {RUNS_ROOT} @ test epoch):")
    for model, by_mat in runs.items():
        for system in SYSTEMS:
            folder, epoch = by_mat[system["mat"]]
            print(f"  {model:9s} {system['mat']:5s}: {folder} @{epoch}")
    print(f"Outputs -> {PAPER_PLOT_DIR}")
    if args.list:
        return
    os.makedirs(PAPER_PLOT_DIR, exist_ok=True)

    plt.close("all")
    plt.rcParams.update(
        {
            "font.size": FONT_SIZE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    # Table 4 metrics and the figure condition of each run; per material, one entry per model (MODEL_ORDER)
    table_results, figures = [], []
    for system in SYSTEMS:
        labels, results, metrics_case = [], [], []
        for model, by_mat in runs.items():
            folder, epoch = by_mat[system["mat"]]
            labels.append(MODEL_LABEL[model])
            results.append(load_selected_case(folder, epoch, system["case"]))
            metrics = compute_metrics(folder, epoch)
            metrics_case.append(compute_metrics(folder, epoch, target_case=system["case"]))
            table_results.append({"Material system": system["dataset_name"],
                                  "Model": MODEL_LABEL[model].replace("\n(Arrhenius fit)", ""), **metrics})
        figures.append((labels, results, metrics_case, os.path.join(PAPER_PLOT_DIR, system["fig"])))

    for figure in figures:
        draw_figure(*figure)

    write_tex(table_results, os.path.join(PAPER_PLOT_DIR, "pindiff_baseline_comparison_table.tex"))
    print_table(table_results)
    draw_table(table_results, os.path.join(PAPER_PLOT_DIR, "pindiff_baseline_comparison_table.png"))


if __name__ == "__main__":
    main()
