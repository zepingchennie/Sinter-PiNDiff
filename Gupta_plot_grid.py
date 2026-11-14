import pickle
import sys
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import os
import numpy as np
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from utils.utils import PyTree

# usage: python Gupta_plot_grid.py [output folder, e.g. output_MLP_sweepLR_5k_norm_e1000/Han_lr1e-02_a0.1] [epoch]
outFile_name = sys.argv[1] if len(sys.argv) > 1 else 'output_PiNDiff_Gupta_MgO_D-T-rho-x_k-T-rho_DropRho'
epoch = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
train = 0

fontsize = 14
clr = ['#4DA6FF', '#F08080', '#2ECC71', '#9B59B6', '#F39C12', '#34495E']

def load_model(outFile_name, epoch, mode):
    if 'output_' not in outFile_name:
        outFile_name = "output_" + outFile_name
    HOME = os.getcwd()
    path = os.path.join(HOME, "output"+"/"+outFile_name, "checkpoints")
    if mode == "train":
        Datamt = PyTree.load_model( path , name = "Datamt_epoch{:d}".format(epoch))
    else: 
        if mode == 'val':
            Datamt = PyTree.load_model( path , name = "Datamt_val_epoch{:d}".format(epoch))
        else:
            Datamt = PyTree.load_model( path , name = "Datamt_test_epoch{:d}".format(epoch))
   
    Datamt_keys = list(Datamt.keys())
    for key in Datamt_keys:
        if 'case' in key:
            del Datamt[key]
    return Datamt

def load_data_exp(outFile_name, mode):
    if 'output_' not in outFile_name:
        outFile_name = "output_" + outFile_name
    HOME = os.getcwd()
    path = os.path.join(HOME, "output",outFile_name, "checkpoints",'data_'+mode+'.hdf5')
    print("loading data")
    Data_Exp = pickle.load(open(path, 'rb'))
    return Data_Exp

if train == 1:
    train_test = 'train'
elif train == 2:
    train_test = 'val'
else:
    train_test = 'test'
    
time_unit_conv = 1/60
density_unit_conv = 100
temperature_unit_conv = -273

Datamt = load_model(outFile_name, epoch, train_test)
Data_Exp = load_data_exp(outFile_name, train_test)

Datamt['time']    *= time_unit_conv
Datamt['density'] *= density_unit_conv
if 'grain' in Datamt:
    Datamt['grain']   *= 1e6 # Convert to micrometers
Datamt['Temperature'] += temperature_unit_conv

for case in Data_Exp['case_list']:
    Data_Exp[case]['rho_t'] = Data_Exp[case]['rho_t'].at[:,1].set(Data_Exp[case]['rho_t'][:,1] * density_unit_conv)
    if 'grain_t' in Data_Exp[case]:
        Data_Exp[case]['grain_t'] = Data_Exp[case]['grain_t'].at[:,1].set(Data_Exp[case]['grain_t'][:,1] * 1e6)
        
mu  = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), Datamt)
std = jax.tree_util.tree_map(lambda x: jnp.std(x, axis=0),  Datamt)

# Extract temperature
temp_all = np.array(mu['Temperature'][-1, :, 0, 0])

unique_temps = [1450, 1500, 1550, 1600, 1650]
num_cases = len(unique_temps)

plt.close("all")
plt.rcParams['font.size'] = fontsize

fig, axes = plt.subplots(
    2, num_cases, 
    figsize=(3.5 * num_cases, 6), 
    gridspec_kw={'wspace': 0.0, 'hspace': 0.4},
    sharey='row', 
    sharex=False
)

for i, temp_target in enumerate(unique_temps):
    ax_rho = axes[0, i]
    ax_grain = axes[1, i]
    
    # Find case matching temp_target
    case = np.argmin(np.abs(temp_all - temp_target))
    case_name = Data_Exp['case_list'][case]
    
    time_pred = mu['time']
    rho_pred = mu['density'][:, case, 0, 0]
    rho_std = std['density'][:, case, 0, 0]
    
    grain_pred = mu['grain'][:, case, 0, 0]
    grain_std = std['grain'][:, case, 0, 0]
    
    # Experimental density
    t_exp_rho = Data_Exp[case_name]['rho_t'][:, 0] * time_unit_conv
    exp_rho = Data_Exp[case_name]['rho_t'][:, 1]
    
    if 'cases_train' in Data_Exp and case_name in Data_Exp['cases_train']:
        markerfacecolor = 'black'
    else:
        markerfacecolor = 'none'
        
    ax_rho.plot(t_exp_rho, exp_rho, marker='o', markerfacecolor=markerfacecolor, markeredgecolor='black', linestyle='None', markersize=6, zorder=3)
    
    # Plot model prediction for density up to max experimental time + 10%
    max_t_rho = np.max(t_exp_rho) if len(t_exp_rho) > 0 else 100
    plot_limit_rho = max_t_rho * 1.1
    idx_plot_rho = time_pred <= plot_limit_rho
    
    ax_rho.plot(time_pred[idx_plot_rho], rho_pred[idx_plot_rho], color=clr[0], zorder=2)
    ax_rho.fill_between(time_pred[idx_plot_rho], (rho_pred - 3*rho_std)[idx_plot_rho], (rho_pred + 3*rho_std)[idx_plot_rho], color=clr[0], alpha=0.15, zorder=1)
    
    ax_rho.set_title(f"{int(temp_target)}$^\circ$C", fontsize=16)
    
    # Experimental grain size
    if temp_target == 1650:
        # No experimental data for 1650C grain size
        ax_grain.text(0.5, 0.5, 'No experimental data', horizontalalignment='center', verticalalignment='center', transform=ax_grain.transAxes, fontsize=16, color='black')
        max_t_grain = max_t_rho
        plot_limit_grain = max_t_grain * 1.1
    else:
        if 'grain_t' in Data_Exp[case_name]:
            t_exp_grain = Data_Exp[case_name]['grain_t'][:, 0] * time_unit_conv
            exp_grain = Data_Exp[case_name]['grain_t'][:, 1]
            
            ax_grain.plot(t_exp_grain, exp_grain, marker='o', markerfacecolor=markerfacecolor, markeredgecolor='black', linestyle='None', markersize=6, zorder=3)
            
            max_t_grain = np.max(t_exp_grain) if len(t_exp_grain) > 0 else max_t_rho
        else:
            max_t_grain = max_t_rho # Default if no data
            
        plot_limit_grain = max_t_grain * 1.1
        idx_plot_grain = time_pred <= plot_limit_grain
        
        ax_grain.plot(time_pred[idx_plot_grain], grain_pred[idx_plot_grain], color=clr[1], zorder=2)
        ax_grain.fill_between(time_pred[idx_plot_grain], (grain_pred - 3*grain_std)[idx_plot_grain], (grain_pred + 3*grain_std)[idx_plot_grain], color=clr[1], alpha=0.15, zorder=1)
    
    # Optional: adjust xlim to ensure exactly matching experimental window
    ax_rho.set_xlim(-0.05 * max_t_rho, plot_limit_rho)
    ax_grain.set_xlim(-0.05 * max_t_grain, plot_limit_grain)

    # Enable x-ticks for top row since they have different time scales
    ax_rho.tick_params(labelbottom=True)

    # Set labels
    if i == 0:
        ax_rho.set_ylabel("Density, % T.D.", fontsize=14)
        ax_grain.set_ylabel("Grain size, $\mu$m", fontsize=14)
    else:
        ax_rho.tick_params(left=False, labelleft=False)
        ax_grain.tick_params(left=False, labelleft=False)
        
    if i == num_cases // 2:
        ax_rho.set_xlabel("Time, Min", fontsize=16)
        ax_grain.set_xlabel("Time, Min", fontsize=16)

fig.suptitle(r"Temperature, $^\circ$C", fontsize=16)

train_exp_line = mlines.Line2D([], [], color='black', marker='o', linestyle='None',
                          markersize=6, markerfacecolor='black', label='Training data')
test_exp_line = mlines.Line2D([], [], color='black', marker='o', linestyle='None',
                          markersize=6, markerfacecolor='none', markeredgecolor='black', label='Testing data')
model_pred_line = mlines.Line2D([], [], color='black', marker='None', linestyle='-',
                          label='Model prediction')
pred_uncert_patch = mpatches.Patch(color='gray', alpha=0.3, label='Prediction uncertainty')

fig.legend(handles=[train_exp_line, test_exp_line, model_pred_line, pred_uncert_patch],
           loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.1), fontsize=14)

os.makedirs(f"output/{outFile_name}/plots", exist_ok=True)
plt.savefig(f"output/{outFile_name}/plots/density_grain_time_grid_{epoch}.png", bbox_inches='tight', dpi=300)
