import os
import pickle
import sys

import jax
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.utils import PyTree

# -----------------------------------------------------------------------------
# Figure settings
# -----------------------------------------------------------------------------
FONT_SIZE = 14.0
UNCERTAINTY_MULTIPLIER = 3.0

DENSITY_COLOR = "#3B82C4"
GRAIN_COLOR = "#D96B66"
DATA_COLOR = "#202020"
BAND_ALPHA = 0.12

MODELS = [
    {
        "name": "MLP",
        "epoch": 2000,
        "folders": [
            "output_MLP_Gupta_MgO_D-T-rho-x_k-T-rho",
            "output_MLP_Han_D-T-rho-x_k-T-rho",
            "output_MLP_Laha_inter1315160p4p_D-T-rho-x_k-T-rho",
            # "output_MLP_Laha_inter1315160p4p_D-T-rho-x_k-T-rho_RhoPrefactor1",
        ],
    },
    {
        "name": "ResNet",
        "epoch": 2000,
        "folders": [
            "output_ResNet_Gupta_MgO_D-T-rho-x_k-T-rho",
            "output_ResNet_Han_D-T-rho-x_k-T-rho",
            "output_ResNet_Laha_inter1315160p4p_D-T-rho-x_k-T-rho",
        ],
    },
    {
        "name": "Sinter-PiNDiff\n(This work)",
        "epoch": 1000,
        "folders": [
            "output_PiNDiff_Gupta_MgO_D-T-rho-x_k-T-rho_RhoPrefactor_debug",
            "output_PiNDiff_Han_D-T-rho-x_k-T-rho_RhoPrefactor_debug",
            "output_PiNDiff_Laha_inter1315160p4p_D-T-rho-x_k-T-rho_RhoPrefactor_debug",
        ],
    },
]

SYSTEMS = [
    {
        "header": "Pure MgO",
        "case": "case_MgO_1600",
        "dataset_name": "Pure MgO",
    },
    {
        "header": "Al-doped ZnO",
        "case": "case_0p60Al_1200",
        "dataset_name": "Al-doped ZnO",
    },
    {
        "header": "CaO-doped ThO$_2$",
        "case": "case_8p80CaO_1550",
        "dataset_name": "CaO-doped ThO$_2$",
    },
]

TOLERANCE_DENSITY = 1e-6
TOLERANCE_GRAIN = 1e-6

PROPERTY_INFO = {
    "density": {
        "exp_key": "rho_t",
        "pred_key": "density",
    },
    "grain": {
        "exp_key": "grain_t",
        "pred_key": "grain",
    },
}

def load_model(out_file_name, epoch, mode="test"):
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    path = os.path.join(project_root, "output", out_file_name, "checkpoints")

    if mode == "train":
        name = f"Datamt_epoch{epoch:d}"
    elif mode == "val":
        name = f"Datamt_val_epoch{epoch:d}"
    else:
        name = f"Datamt_test_epoch{epoch:d}"

    datamt = PyTree.load_model(path, name=name)
    return {key: value for key, value in datamt.items() if "case" not in key}


def load_data_exp(out_file_name, mode="test"):
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    path = os.path.join(
        project_root,
        "output",
        out_file_name,
        "checkpoints",
        f"data_{mode}.hdf5",
    )
    with open(path, "rb") as file:
        return pickle.load(file)


def ensemble_statistics(tree):
    """Return NumPy ensemble means and standard deviations."""
    mean = jax.tree_util.tree_map(lambda x: np.asarray(x).mean(axis=0), tree)
    std = jax.tree_util.tree_map(lambda x: np.asarray(x).std(axis=0), tree)
    return mean, std


def load_selected_case(folder, epoch, case_name):
    """Load one held-out case without mutating the saved model/data objects."""
    datamt = load_model(folder, epoch, "test")
    data_exp = load_data_exp(folder, "test")
    mu, std = ensemble_statistics(datamt)

    if case_name not in data_exp["case_list"]:
        raise ValueError(
            f"{case_name!r} was not found in {folder!r}. "
            f"Available cases: {data_exp['case_list']}"
        )

    case_idx = data_exp["case_list"].index(case_name)
    result = {
        "time": np.asarray(mu["time"]) / 60.0,
        "rho_mean": np.asarray(mu["density"][:, case_idx, 0, 0]) * 100.0,
        "rho_std": np.asarray(std["density"][:, case_idx, 0, 0]) * 100.0,
        "rho_t_exp": np.asarray(data_exp[case_name]["rho_t"][:, 0]) / 60.0,
        "rho_exp": np.asarray(data_exp[case_name]["rho_t"][:, 1]) * 100.0,
        "grain_mean": None,
        "grain_std": None,
        "grain_t_exp": np.array([]),
        "grain_exp": np.array([]),
    }

    if "grain" in mu:
        result["grain_mean"] = (
            np.asarray(mu["grain"][:, case_idx, 0, 0]) * 1.0e6
        )
        result["grain_std"] = (
            np.asarray(std["grain"][:, case_idx, 0, 0]) * 1.0e6
        )

    if "grain_t" in data_exp[case_name]:
        grain_data = np.asarray(data_exp[case_name]["grain_t"])
        if len(grain_data) > 0:
            result["grain_t_exp"] = grain_data[:, 0] / 60.0
            result["grain_exp"] = grain_data[:, 1] * 1.0e6

    return result

def get_experimental_points(data_exp, case_name, property_name):
    """Return valid experimental time/value pairs (time in seconds, value unscaled)."""
    info = PROPERTY_INFO[property_name]
    case = data_exp[case_name]
    if info["exp_key"] not in case:
        return np.empty((0, 2), dtype=float)
    rows = []
    for row in case[info["exp_key"]]:
        time_seconds = float(row[0])
        value = float(row[1])
        if time_seconds > 0.0 and value > 0.0:
            rows.append((time_seconds, value))
    return np.asarray(rows, dtype=float).reshape(-1, 2)

def extract_predictions(ensemble, data_exp, case_name, property_name):
    info = PROPERTY_INFO[property_name]
    case_index = list(data_exp["case_list"]).index(case_name)
    time_array = np.asarray(ensemble["time"]).squeeze()
    if time_array.ndim > 1:
        time_array = time_array[0]
    time_minutes = time_array / 60.0

    pred_array = np.asarray(ensemble[info["pred_key"]])
    
    pred_case = pred_array[:, :, case_index, ...]
    num_seeds, num_times = pred_case.shape[0], pred_case.shape[1]
    pred_case_mean = pred_case.reshape(num_seeds, num_times, -1).mean(axis=-1)

    rows = get_experimental_points(data_exp, case_name, property_name)
    if len(rows) == 0:
        return np.array([]), np.array([]), pred_case_mean
    
    true_values = []
    pred_values = []
    
    for time_seconds, experimental_value in rows:
        time_m = time_seconds / 60.0
        idx = int(np.argmin(np.abs(time_minutes - time_m)))
        true_values.append(experimental_value)
        pred_values.append(pred_case_mean[:, idx])

    true_values = np.asarray(true_values, dtype=float)
    pred_values = np.asarray(pred_values, dtype=float).T
    
    return true_values, pred_values, pred_case_mean

def aggregate_across_seeds(values):
    if len(values) == 0:
        return np.nan, np.nan
    if len(values) == 1:
        return values[0], np.nan
    return np.mean(values), np.std(values, ddof=1)

def compute_metrics(folder, epoch, target_case=None):
    ens = load_model(folder, epoch, "test")
    exp_test = load_data_exp(folder, "test")
    if target_case is not None:
        case_list = [target_case]
    else:
        case_list = list(exp_test["cases_test"])

    spans = {}
    for prop in ["density", "grain"]:
        vals = []
        for case_name in case_list:
            rows = get_experimental_points(exp_test, case_name, prop)
            if len(rows) > 0:
                vals.extend(rows[:, 1])
        if len(vals) < 2:
            spans[prop] = np.nan
        else:
            spans[prop] = np.ptp(vals)

    num_seeds = np.asarray(ens["density"]).shape[0]

    sse_rho = np.zeros(num_seeds)
    count_rho = 0
    sse_g = np.zeros(num_seeds)
    count_g = 0
    
    sum_mae_rho = np.zeros(num_seeds)
    count_case_rho = 0
    sum_mape_g = np.zeros(num_seeds)
    count_case_g = 0

    total_violations = np.zeros(num_seeds)
    total_possible_violations = 0

    for case_name in case_list:
        true_rho, pred_rho, pred_rho_traj = extract_predictions(ens, exp_test, case_name, "density")
        true_g, pred_g, pred_g_traj = extract_predictions(ens, exp_test, case_name, "grain")

        if len(true_rho) > 0:
            sse_rho += np.sum((pred_rho - true_rho)**2, axis=1)
            count_rho += len(true_rho)
            sum_mae_rho += np.abs(pred_rho[:, -1] - true_rho[-1]) * 100.0
            count_case_rho += 1

        if len(true_g) > 0:
            sse_g += np.sum((pred_g - true_g)**2, axis=1)
            count_g += len(true_g)
            sum_mape_g += np.abs((pred_g[:, -1] - true_g[-1]) / true_g[-1]) * 100.0
            count_case_g += 1

        time_array = np.asarray(ens["time"]).squeeze()
        if time_array.ndim > 1:
            time_array = time_array[0]
        eval_steps = np.arange(len(time_array))
        
        max_pos = (len(eval_steps) - 1) * 2
        if max_pos > 0:
            for t in range(len(eval_steps) - 1):
                d_curr = pred_rho_traj[:, t]
                d_next = pred_rho_traj[:, t+1]
                total_violations += (d_next < d_curr - TOLERANCE_DENSITY).astype(float)
                
                g_curr = pred_g_traj[:, t]
                g_next = pred_g_traj[:, t+1]
                total_violations += (g_next < g_curr - TOLERANCE_GRAIN).astype(float)
                
            total_possible_violations += max_pos

    seed_nrmse_rho = np.sqrt(sse_rho / count_rho) / spans["density"] * 100.0 if count_rho > 0 else np.full(num_seeds, np.nan)
    seed_nrmse_g = np.sqrt(sse_g / count_g) / spans["grain"] * 100.0 if count_g > 0 else np.full(num_seeds, np.nan)
    seed_mae_rho = sum_mae_rho / count_case_rho if count_case_rho > 0 else np.full(num_seeds, np.nan)
    seed_mape_g = sum_mape_g / count_case_g if count_case_g > 0 else np.full(num_seeds, np.nan)

    m_nrmse_rho, std_nrmse_rho = aggregate_across_seeds(seed_nrmse_rho)
    m_nrmse_g, std_nrmse_g = aggregate_across_seeds(seed_nrmse_g)
    m_mae_rho, std_mae_rho = aggregate_across_seeds(seed_mae_rho)
    m_mape_g, std_mape_g = aggregate_across_seeds(seed_mape_g)

    return {
        "NRMSE_rho_mean": m_nrmse_rho, "NRMSE_rho_std": std_nrmse_rho,
        "NRMSE_g_mean": m_nrmse_g, "NRMSE_g_std": std_nrmse_g,
        "MAE_rho_mean": m_mae_rho, "MAE_rho_std": std_mae_rho,
        "MAPE_g_mean": m_mape_g, "MAPE_g_std": std_mape_g,
    }

def style_axis(ax):
    ax.tick_params(direction="out", length=3.0, width=0.8, labelsize=FONT_SIZE)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("#4A4A4A")
    ax.set_facecolor("white")
    ax.grid(False)

def plot_prediction(ax, result, quantity, color, x_limit, metrics=None):
    if quantity == "rho":
        mean = result["rho_mean"]
        sigma = result["rho_std"]
        t_exp = result["rho_t_exp"]
        y_exp = result["rho_exp"]
    else:
        mean = result["grain_mean"]
        sigma = result["grain_std"]
        t_exp = result["grain_t_exp"]
        y_exp = result["grain_exp"]

    ax.scatter(
        t_exp,
        y_exp,
        s=22,
        facecolors="white",
        edgecolors=DATA_COLOR,
        linewidths=1.0,
        zorder=6,
    )

    if mean is not None:
        plot_mask = np.asarray(result["time"]) <= x_limit
        time = np.asarray(result["time"])[plot_mask]
        mean = np.asarray(mean)[plot_mask]
        sigma = np.asarray(sigma)[plot_mask]
        lower = mean - UNCERTAINTY_MULTIPLIER * sigma
        upper = mean + UNCERTAINTY_MULTIPLIER * sigma

        ax.fill_between(
            time,
            lower,
            upper,
            color=color,
            alpha=BAND_ALPHA,
            linewidth=0,
            zorder=1,
        )
        ax.plot(time, mean, color=color, linewidth=1.8, zorder=4)

    ax.set_xlim(-0.035 * x_limit, x_limit)
    style_axis(ax)

    if metrics:
        if quantity == "rho":
            text = f"NRMSE: {metrics['NRMSE_rho_mean']:.2f}%\nMAE: {metrics['MAE_rho_mean']:.2f}"
            if np.isnan(metrics['NRMSE_rho_mean']): text = ""
        else:
            text = f"NRMSE: {metrics['NRMSE_g_mean']:.2f}%\nMAPE: {metrics['MAPE_g_mean']:.2f}%"
            if np.isnan(metrics['NRMSE_g_mean']): text = ""
        
        if text:
            ax.text(0.95, 0.05, text, transform=ax.transAxes, fontsize=10, 
                    verticalalignment='bottom', horizontalalignment='right', 
                    bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=2.0))

def main():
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

    # 1. Load data and compute metrics
    results = {}
    metrics_all = {}
    metrics_case = {}
    table_results = []
    
    for system_idx, system in enumerate(SYSTEMS):
        results[system_idx] = {}
        metrics_all[system_idx] = {}
        metrics_case[system_idx] = {}
        for model_idx, model in enumerate(MODELS):
            folder = model["folders"][system_idx]
            # Load case for plotting
            results[system_idx][model_idx] = load_selected_case(
                folder, model["epoch"], system["case"]
            )
            # Compute dataset metrics
            metrics = compute_metrics(folder, model["epoch"])
            metrics_all[system_idx][model_idx] = metrics
            
            # Compute case metrics for subplot labels
            case_metrics = compute_metrics(folder, model["epoch"], target_case=system["case"])
            metrics_case[system_idx][model_idx] = case_metrics
            
            # Store for table
            model_name = model["name"].replace("\n(Ours)", "")
            table_row = {
                "Material system": system["dataset_name"],
                "Model": model_name,
            }
            table_row.update(metrics)
            table_results.append(table_row)

    # 2. Generate plots
    for system_idx, system in enumerate(SYSTEMS):
        fig, axes = plt.subplots(
            nrows=2, ncols=3, 
            figsize=(3.5 * 3, 6.0), 
            gridspec_kw={'wspace': 0.4, 'hspace': 0.4},
            facecolor="white"
        )

        system_results = [results[system_idx][idx] for idx in range(len(MODELS))]

        max_rho_time = max(np.max(item["rho_t_exp"]) for item in system_results)
        max_grain_time = max(
            (np.max(item["grain_t_exp"]) for item in system_results if item["grain_t_exp"].size > 0),
            default=0.0
        )
        rho_x_limit = 1.06 * max_rho_time
        grain_x_limit = 1.06 * max_grain_time if max_grain_time > 0 else 1.0

        for model_idx, model in enumerate(MODELS):
            ax_rho = axes[0, model_idx]
            ax_grain = axes[1, model_idx]

            ax_rho.set_title(
                model["name"],
                fontsize=16.0,
                pad=20,
            )

            result = results[system_idx][model_idx]
            metrics = metrics_case[system_idx][model_idx]

            plot_prediction(
                ax_rho,
                result,
                "rho",
                DENSITY_COLOR,
                rho_x_limit,
                metrics
            )
            plot_prediction(
                ax_grain,
                result,
                "grain",
                GRAIN_COLOR,
                grain_x_limit,
                metrics
            )

            ax_rho.tick_params(labelbottom=True)

            if model_idx == 0:
                ax_rho.set_ylabel("Density, % T.D.", fontsize=14.0)
                ax_grain.set_ylabel(r"Grain size, $\mu$m", fontsize=14.0)

            if model_idx == len(MODELS) // 2:
                ax_rho.set_xlabel("Time, Min", fontsize=16.0)
                ax_grain.set_xlabel("Time, Min", fontsize=16.0)
            else:
                ax_rho.set_xlabel("")
                ax_grain.set_xlabel("")

        test_data_handle = mlines.Line2D(
            [],
            [],
            color=DATA_COLOR,
            marker="o",
            linestyle="None",
            markersize=5.0,
            markerfacecolor="white",
            markeredgewidth=1.0,
            label="Testing data",
        )
        mean_handle = mlines.Line2D(
            [], [], color="#303030", linewidth=1.8, label="Model prediction"
        )
        uncertainty_handle = mpatches.Patch(
            facecolor="#808080",
            edgecolor="none",
            alpha=BAND_ALPHA,
            label="Prediction uncertainty",
        )

        fig.legend(
            handles=[
                test_data_handle,
                mean_handle,
                uncertainty_handle,
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, -0.1),
            ncol=3,
            fontsize=14.0,
            columnspacing=1.5,
            handlelength=2.0,
        )

        if system_idx == 0:
            png_path = "model_comparison_MgO_prefactor.png"
        elif system_idx == 1:
            png_path = "model_comparison_Al_ZnO_prefactor.png"
        else:
            png_path = "model_comparison_CaO_ThO2_prefactor.png"

        fig.savefig('/home/zeping/projects/PiNDiff_sintering_isothermal/paper_plot/'+png_path, dpi=300, facecolor="white", bbox_inches='tight')
        plt.close(fig)
        print(f"Saved PNG to {'paper_plot/'+png_path}")

    # 3. Generate Publication Quality Table using Matplotlib
    fig, ax = plt.subplots(figsize=(8.5, 3.5))
    ax.axis('off')
    
    cols_x = [0.0, 0.18, 0.40, 0.60, 0.80, 1.00]
    
    y_top = 1.06
    y_head1 = 0.98
    y_head2 = 0.87
    y_bot = 0.78
    row_h = 0.09
    
    # Top rule
    ax.plot([0, 1.05], [y_top, y_top], color='black', lw=1.5, transform=ax.transAxes, clip_on=False)
    
    # Headers Row 1
    ax.text(cols_x[0], (y_head1+y_head2)/2, "Material\nsystem", ha='left', va='center', transform=ax.transAxes, fontsize=10)
    ax.text(cols_x[1], (y_head1+y_head2)/2, "Model", ha='left', va='center', transform=ax.transAxes, fontsize=10)
    
    ax.text((cols_x[2]+cols_x[3])/2, y_head1, "Trajectory error", ha='center', va='center', transform=ax.transAxes, fontsize=10)
    ax.text((cols_x[4]+cols_x[5])/2, y_head1, "Final-state error", ha='center', va='center', transform=ax.transAxes, fontsize=10)
    
    # Headers Row 2
    ax.text(cols_x[2], y_head2, r"$\mathrm{NRMSE}_{\rho}$" + "\n(%)", ha='center', va='center', transform=ax.transAxes, fontsize=10)
    ax.text(cols_x[3], y_head2, r"$\mathrm{NRMSE}_{G}$" + "\n(%)", ha='center', va='center', transform=ax.transAxes, fontsize=10)
    ax.text(cols_x[4], y_head2, r"$\mathrm{MAE}_{\rho,\mathrm{f}}$" + "\n(p.p.)", ha='center', va='center', transform=ax.transAxes, fontsize=10)
    ax.text(cols_x[5], y_head2, r"$\mathrm{MAPE}_{G,\mathrm{f}}$" + "\n(%)", ha='center', va='center', transform=ax.transAxes, fontsize=10)
    
    # Mid rule
    ax.plot([0, 1.05], [y_bot, y_bot], color='black', lw=1.0, transform=ax.transAxes, clip_on=False)
    
    metrics_list = [
        ("NRMSE_rho", 1), ("NRMSE_g", 1), 
        ("MAE_rho", 2), ("MAPE_g", 1)
    ]
    
    y = y_bot - row_h + 0.02
    
    for ds_idx, system in enumerate(SYSTEMS):
        d_name = system["dataset_name"]
        subset = [r for r in table_results if r["Material system"] == d_name]
        
        # Find best values (minimum)
        best_vals = {}
        for m, _ in metrics_list:
            valid_means = [r[f"{m}_mean"] for r in subset if not np.isnan(r[f"{m}_mean"])]
            if len(valid_means) > 0:
                best_vals[m] = min(valid_means)
            else:
                best_vals[m] = np.nan
                
        for i, row in enumerate(subset):
            model = row["Model"]
            if i == 1:
                disp_name = d_name.replace(" ", "\n") if d_name == "CaO-doped ThO$_2$" else d_name
                ax.text(cols_x[0], y, disp_name, ha='left', va='center', transform=ax.transAxes, fontsize=10)
            
            ax.text(cols_x[1], y, model, ha='left', va='center', transform=ax.transAxes, fontsize=10)
            
            for j, (m, dec) in enumerate(metrics_list):
                mean_v = row[f"{m}_mean"]
                std_v = row[f"{m}_std"]
                is_best = not np.isnan(mean_v) and not np.isnan(best_vals[m]) and np.abs(mean_v - best_vals[m]) < 1e-5
                
                x_pos = cols_x[j+2]
                
                if np.isnan(mean_v):
                    ax.text(x_pos, y, "--", ha='center', va='center', transform=ax.transAxes, fontsize=10)
                elif np.isnan(std_v):
                    mean_str = f"{mean_v:.{dec}f}"
                    if is_best:
                        mean_str = r"$\mathbf{" + mean_str + "}$"
                    ax.text(x_pos, y, mean_str, ha='center', va='center', transform=ax.transAxes, fontsize=10)
                else:
                    mean_str = f"{mean_v:.{dec}f}"
                    std_str = f"{std_v:.{dec}f}"
                    pm_str = r"$\pm$"
                    
                    if is_best:
                        mean_str = r"$\mathbf{" + mean_str + "}$"
                        std_str = r"$\mathbf{" + std_str + "}$"
                        pm_str = r"$\mathbf{\pm}$"
                        
                    ax.text(x_pos - 0.015, y, mean_str, ha='right', va='center', transform=ax.transAxes, fontsize=10)
                    ax.text(x_pos, y, pm_str, ha='center', va='center', transform=ax.transAxes, fontsize=10)
                    ax.text(x_pos + 0.015, y, std_str, ha='left', va='center', transform=ax.transAxes, fontsize=10)
                
            y -= row_h
            
        if ds_idx < len(SYSTEMS) - 1:
            extra_spacing = 0.05
            y -= extra_spacing / 2
            ax.plot([0, 1.05], [y + row_h/2, y + row_h/2], color='black', lw=0.5, transform=ax.transAxes, clip_on=False)
            y -= extra_spacing / 2
            
    # Bottom rule
    extra_spacing_bottom = 0.05
    y -= extra_spacing_bottom / 2
    ax.plot([0, 1.05], [y + row_h/2, y + row_h/2], color='black', lw=1.5, transform=ax.transAxes, clip_on=False)

    plt.savefig("/home/zeping/projects/PiNDiff_sintering_isothermal/paper_plot/pindiff_baseline_comparison_table_prefactor.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("Saved publication quality table to paper_plot/pindiff_baseline_comparison_table.png")

if __name__ == "__main__":
    main()
