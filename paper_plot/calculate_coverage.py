"""
Calculates the empirical coverage of the Sinter-PiNDiff ensemble uncertainty bands 
and outputs a publication-quality PNG table.
"""
import os
import pickle
import sys
import numpy as np
import jax

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.utils import PyTree

SYSTEMS = [
    {
        "header": "Pure MgO",
        "dataset_name": "Pure MgO",
        "folder": "output_PiNDiff_Gupta_MgO_D-T-rho-x_k-T-rho_RhoPrefactor"
    },
    {
        "header": "Al-doped ZnO",
        "dataset_name": "Al-doped ZnO",
        "folder": "output_PiNDiff_Han_D-T-rho-x_k-T-rho_RhoPrefactor"
    },
    {
        "header": "CaO-doped ThO$_2$",
        "dataset_name": "CaO-doped ThO$_2$",
        "folder": "output_PiNDiff_Laha_inter1315160p4p_D-T-rho-x_k-T-rho_RhoPrefactor"
    },
]

EPOCH = 1000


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

def get_experimental_points(data_exp, case_name, property_name):
    info = PROPERTY_INFO[property_name]
    case = data_exp[case_name]
    if info["exp_key"] not in case:
        return np.empty((0, 2), dtype=float)
    rows = []
    
    # We explicitly skip the first point of the array, which is the initial condition (t=0)
    data_points = case[info["exp_key"]]
    if len(data_points) > 1:
        for row in data_points[1:]:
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
        return np.array([]), np.array([])
    
    true_values = []
    pred_values = []
    
    for time_seconds, experimental_value in rows:
        time_m = time_seconds / 60.0
        idx = int(np.argmin(np.abs(time_minutes - time_m)))
        # Scale to physical units
        if property_name == "density":
            exp_val = experimental_value * 100.0
            pred_val = pred_case_mean[:, idx] * 100.0
        else:
            exp_val = experimental_value * 1.0e6
            pred_val = pred_case_mean[:, idx] * 1.0e6
            
        true_values.append(exp_val)
        pred_values.append(pred_val)

    true_values = np.asarray(true_values, dtype=float)
    pred_values = np.asarray(pred_values, dtype=float) # Shape: (num_points, num_seeds)
    
    return true_values, pred_values

def main():
    table_data = []
    
    for system in SYSTEMS:
        folder = system["folder"]
        dataset_name = system["dataset_name"]
        
        ens = load_model(folder, EPOCH, "test")
        exp_test = load_data_exp(folder, "test")
        case_list = list(exp_test["cases_test"])
        
        for prop in ["density", "grain"]:
            all_true = []
            all_pred = []
            
            for case_name in case_list:
                true_vals, pred_vals = extract_predictions(ens, exp_test, case_name, prop)
                if len(true_vals) > 0:
                    all_true.extend(true_vals)
                    all_pred.extend(pred_vals)
                    
            N_test = len(all_true)
            
            if N_test == 0:
                table_data.append((dataset_name, prop, 0, 0, 0.0, 0, 0.0))
                continue
                
            all_true = np.asarray(all_true)
            all_pred = np.asarray(all_pred) # Shape: (N_test, 5)
            
            Ne = all_pred.shape[1]
                
            means = all_pred.mean(axis=1)
            # population standard deviation
            stds = all_pred.std(axis=1, ddof=0)
            
            diffs = np.abs(all_true - means)
            
            covered_2sigma = diffs <= 2 * stds
            covered_3sigma = diffs <= 3 * stds
                    
            n_2sigma = np.sum(covered_2sigma)
            n_3sigma = np.sum(covered_3sigma)
            
            f_2sigma = n_2sigma / N_test
            f_3sigma = n_3sigma / N_test
            
            table_data.append((dataset_name, prop, N_test, n_2sigma, f_2sigma, n_3sigma, f_3sigma))
            
    # Generate Publication Quality Table using Matplotlib
    import matplotlib.pyplot as plt
    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(8.5, 3.5))
    ax.axis('off')
    
    cols_x = [0.0, 0.25, 0.45, 0.70, 0.95]
    
    y_top = 1.06
    y_head = 0.95
    y_bot = 0.85
    row_h = 0.12
    
    # Top rule
    ax.plot([0, 1.05], [y_top, y_top], color='black', lw=1.5, transform=ax.transAxes, clip_on=False)
    
    # Headers
    ax.text(cols_x[0], y_head, "Material system", ha='left', va='center', transform=ax.transAxes)
    ax.text(cols_x[1], y_head, "Observable", ha='left', va='center', transform=ax.transAxes)
    ax.text(cols_x[2], y_head, "Test points", ha='center', va='center', transform=ax.transAxes)
    ax.text(cols_x[3], y_head, r"Within $\pm2\sigma$", ha='center', va='center', transform=ax.transAxes)
    ax.text(cols_x[4], y_head, r"Within $\pm3\sigma$", ha='center', va='center', transform=ax.transAxes)
    
    # Mid rule
    ax.plot([0, 1.05], [y_bot, y_bot], color='black', lw=1.0, transform=ax.transAxes, clip_on=False)
    
    y = y_bot - row_h + 0.02
    
    last_mat = None
    for i, row in enumerate(table_data):
        mat, prop, n, n2, f2, n3, f3 = row
        prop_str = "Density" if prop == "density" else "Grain size"
        if mat == "Pure MgO":
            mat_latex = "MgO"
        elif mat == "CaO-doped ThO$_2$":
            mat_latex = "CaO-doped ThO$_2$"
        else:
            mat_latex = mat
            
        if n == 0:
            s2, s3 = "-", "-"
        else:
            s2 = f"{n2}/{n} ({f2*100:.1f}%)"
            s3 = f"{n3}/{n} ({f3*100:.1f}%)"
            
        if last_mat is not None and last_mat != mat:
            y -= 0.03
            ax.plot([0, 1.05], [y + row_h/2, y + row_h/2], color='black', lw=0.5, transform=ax.transAxes, clip_on=False)
            y -= 0.03
            
        if prop == "density":
            # Print the material system name vertically centered between the two rows
            ax.text(cols_x[0], y - row_h/2, mat_latex, ha='left', va='center', transform=ax.transAxes)
            
        ax.text(cols_x[1], y, prop_str, ha='left', va='center', transform=ax.transAxes)
        ax.text(cols_x[2], y, str(n), ha='center', va='center', transform=ax.transAxes)
        ax.text(cols_x[3], y, s2, ha='center', va='center', transform=ax.transAxes)
        ax.text(cols_x[4], y, s3, ha='center', va='center', transform=ax.transAxes)
        
        last_mat = mat
        y -= row_h
        
    # Bottom rule
    y -= 0.03
    ax.plot([0, 1.05], [y + row_h/2, y + row_h/2], color='black', lw=1.5, transform=ax.transAxes, clip_on=False)

    plt.savefig("/home/zeping/projects/PiNDiff_sintering_isothermal/paper_plot/uncertainty_coverage_table.png", dpi=300, bbox_inches='tight', facecolor="white")
    plt.close(fig)
    print("Saved publication quality table to uncertainty_coverage_table.png")

if __name__ == '__main__':
    main()
