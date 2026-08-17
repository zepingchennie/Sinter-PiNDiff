import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp

from utils.utils import PyTree

# ── Configuration ──────────────────────────────────────────────────────────────
out_models = [
    "output_ND_increment_2", 
    "output_ND_increment_3", 
    "output_ND_increment_4", 
    "output_ND_81317"
]
num_train_cases = [2, 3, 4, 5]

epoch = 500
train_test = "test"

time_unit_conv, D_rho_unit_conv, k_g_unit_conv = 1/60, 1e18, 1e18
grain_unit_conv, density_unit_conv, temperature_unit_conv, ramp_unit_conv = 1e9, 100, -273, 1

clr = ["#4C9ED9", "#2AA198", "#E67E22", "#C44E52", "#8172B2", "#34495E", "#F39C12"]

# ── Helper functions ───────────────────────────────────────────────────────────

def set_mpl_style(font_family="DejaVu Sans", base_size=16, bold=False):
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": base_size, "axes.titlesize": base_size, "axes.labelsize": base_size,
        "xtick.labelsize": base_size, "ytick.labelsize": base_size, "legend.fontsize": base_size,
        "axes.labelweight": "bold" if bold else "normal",
        "axes.titleweight": "bold" if bold else "normal",
        "font.weight": "bold" if bold else "normal",
        "font.family": font_family,
        "axes.linewidth": 1.5,
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
    })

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
    print(f"Loading data for {outFile_name}...")
    Data_Exp = pickle.load(open(path, 'rb'))
    return Data_Exp

def scale_exp_series(arr, unit_conv):
    arr_np = np.array(arr)
    if arr_np.ndim == 2 and arr_np.shape[1] >= 2:
        arr_out = arr_np.copy()
        arr_out[:, 1] = arr_out[:, 1] * unit_conv
        return arr_out
    elif arr_np.ndim == 1: return arr_np * unit_conv
    elif arr_np.ndim == 0: return arr_np.item() * unit_conv
    else: return arr_np * unit_conv

def calc_mse_for_model(outFile_name):
    Datamt = load_model(outFile_name, epoch, train_test)
    Data_Exp = load_data_exp(outFile_name, train_test)
    cases_test = Data_Exp['cases_test']

    Datamt["time"] *= time_unit_conv
    Datamt["grain"] *= grain_unit_conv
    Datamt["density"] *= density_unit_conv

    for case in Data_Exp['case_list']:
        if "rho_t" in Data_Exp[case]:
            Data_Exp[case]["rho_t"] = scale_exp_series(Data_Exp[case]["rho_t"], density_unit_conv)
        if "grain_t" in Data_Exp[case]:
            Data_Exp[case]["grain_t"] = scale_exp_series(Data_Exp[case]["grain_t"], grain_unit_conv)

    mu = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), Datamt)
    case_list = Data_Exp["case_list"]
    name2idx = {str(name): i for i, name in enumerate(list(case_list))}
    test_indices = [name2idx[n] for n in cases_test if n in name2idx]

    mse_density = []
    mse_grain = []

    for idx in test_indices:
        case_name = str(case_list[int(idx)])
        
        nx = mu["density"].shape[2]
        ix, iz = nx - 1, 0
        t_pred = np.array(mu["time"]).squeeze()
        
        # Density MSE
        if "rho_t" in Data_Exp[case_name]:
            arr = np.array(Data_Exp[case_name]["rho_t"])
            if arr.size > 0:
                t_exp = arr[:, 0] * time_unit_conv
                y_exp = arr[:, 1]
                y_pred_density = np.array(mu["density"][:, idx, ix, iz])
                y_pred_interp = np.interp(t_exp, t_pred, y_pred_density)
                mse = np.mean((y_pred_interp - y_exp)**2)
                mse_density.append(mse)

        # Grain MSE
        if "grain_t" in Data_Exp[case_name]:
            arr = np.array(Data_Exp[case_name]["grain_t"])
            if arr.size > 0:
                t_exp = arr[:, 0] * time_unit_conv
                y_exp = arr[:, 1]
                y_pred_grain = np.array(mu["grain"][:, idx, ix, iz])
                y_pred_interp = np.interp(t_exp, t_pred, y_pred_grain)
                mse = np.mean((y_pred_interp - y_exp)**2)
                mse_grain.append(mse)

    rmse_d = np.sqrt(np.mean(mse_density)) if mse_density else 0
    rmse_g = np.sqrt(np.mean(mse_grain)) if mse_grain else 0
    return rmse_d, rmse_g

# ── Main Script ────────────────────────────────────────────────────────────────

def main():
    set_mpl_style(font_family="DejaVu Sans", base_size=16, bold=False)
    plt.close("all")

    rmse_d_list = []
    rmse_g_list = []

    for model_name in out_models:
        rmse_d, rmse_g = calc_mse_for_model(model_name)
        rmse_d_list.append(rmse_d)
        rmse_g_list.append(rmse_g)
        print(f"{model_name}: Density RMSE = {rmse_d:.4f}, Grain Size RMSE = {rmse_g:.4f}")

    # Plotting
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Titles and formatting
    axes[0].set_title("Density", pad=15)
    axes[1].set_title("Grain Size", pad=15)

    # Plot Density
    axes[0].plot(num_train_cases, rmse_d_list, marker='o', markersize=8, 
                 linewidth=2.5, color=clr[0], label="Density")
    axes[0].set_ylabel(r"RMSE (% T.D.)")
    
    # Plot Grain Size
    axes[1].plot(num_train_cases, rmse_g_list, marker='s', markersize=8, 
                 linewidth=2.5, color=clr[2], label="Grain Size")
    axes[1].set_ylabel(r"RMSE (nm)")
    
    # Common settings
    subplot_labels = ["(A)", "(B)"]
    for i, ax in enumerate(axes):
        ax.set_xlabel("Number of Training Cases")
        ax.set_xticks(num_train_cases)
        # Subplot labels
        ax.text(-0.1, 1.05, subplot_labels[i], transform=ax.transAxes, 
                fontsize=16, fontweight='bold', va='bottom', ha='right')

    plt.tight_layout()
    
    save_dir = "output"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "rmse_vs_training_cases.png")
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    print(f"\nPlot successfully saved to {save_path}")

if __name__ == "__main__":
    main()