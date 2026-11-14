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

# usage: python Han_plot_grid.py [output folder, e.g. output_MLP_sweepLR_5k_norm_e1000/Han_lr1e-02_a0.1] [epoch]
outFile_name = sys.argv[1] if len(sys.argv) > 1 else 'output_PiNDiff_Han_D-T-rho-x_k-T-rho_DropRho'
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
Datamt['Temperature'] += temperature_unit_conv

for case in Data_Exp['case_list']:
    Data_Exp[case]['rho_t'] = Data_Exp[case]['rho_t'].at[:,1].set(Data_Exp[case]['rho_t'][:,1] * density_unit_conv)
        
mu  = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), Datamt)
std = jax.tree_util.tree_map(lambda x: jnp.std(x, axis=0),  Datamt)

# Extract temperature and x_al
x_al_all = np.array(mu['x_dopant'][-1, :, 0, 0])
temp_all = np.array(mu['Temperature'][-1, :, 0, 0])

# Time index for 120 min
idx_120 = jnp.argmin(jnp.abs(mu['time'] - 120))

unique_x_al = [0.0, 0.08, 0.32, 0.60, 1.20]
num_cases = len(unique_x_al)

plt.close("all")
plt.rcParams['font.size'] = fontsize

fig, axes = plt.subplots(
    1, num_cases, 
    figsize=(3 * num_cases, 3), 
    gridspec_kw={'wspace': 0, 'hspace': 0},
    sharey=True, 
    sharex=True
)

if num_cases == 1:
    axes = [axes]
else:
    axes = axes.flatten()

for i, x_al_target in enumerate(unique_x_al):
    ax = axes[i]
    
    # Find cases matching x_al_target
    case_indices = np.where(np.abs(x_al_all - x_al_target) < 1e-3)[0]
    
    # Sort by temperature
    case_temps = temp_all[case_indices]
    sort_idx = np.argsort(case_temps)
    sorted_case_indices = case_indices[sort_idx]
    
    pred_temps = []
    pred_densities = []
    pred_stds = []
    
    for case in sorted_case_indices:
        pred_temps.append(temp_all[case])
        pred_densities.append(float(mu['density'][idx_120, case, 0, 0]))
        pred_stds.append(float(std['density'][idx_120, case, 0, 0]))
        
        case_name = Data_Exp['case_list'][case]
        
        # Experimental density at 120 min
        t_exp = Data_Exp[case_name]['rho_t'][:, 0] * time_unit_conv
        idx_exp_120 = np.argmin(np.abs(t_exp - 120))
        
        # Only plot if we have data around 120 min (or just use the point)
        if np.abs(t_exp[idx_exp_120] - 120) < 5:
            exp_density = float(Data_Exp[case_name]['rho_t'][idx_exp_120, 1])
            
            if 'cases_train' in Data_Exp and case_name in Data_Exp['cases_train']:
                markerfacecolor = 'black'
            else:
                markerfacecolor = 'none'
                
            ax.plot(temp_all[case], exp_density, marker='o', markerfacecolor=markerfacecolor, markeredgecolor='black', linestyle='None', markersize=7)

    # Plot model prediction line
    if len(pred_temps) > 0:
        pred_temps = np.array(pred_temps)
        pred_densities = np.array(pred_densities)
        pred_stds = np.array(pred_stds)
        ax.plot(pred_temps, pred_densities, color=clr[0])
        ax.fill_between(pred_temps, pred_densities - 3*pred_stds, pred_densities + 3*pred_stds, color=clr[0], alpha=0.15)
    
    if x_al_target.is_integer() or x_al_target == 0.0:
        title_str = f"{int(x_al_target)}"
    else:
        title_str = f"{x_al_target:.2f}"
        
    ax.set_title(title_str, fontsize=16)

    if i != 0:
        ax.tick_params(left=False, labelleft=False)

fig.supxlabel(r"Temperature, $^\circ$C", fontsize=16, y=-0.1)
axes[0].set_ylabel("Density, % T.D.", fontsize=16)
fig.suptitle(r"$x_{Al}$, mol%", fontsize=16, y=1.05)

train_exp_line = mlines.Line2D([], [], color='black', marker='o', linestyle='None',
                          markersize=5, markerfacecolor='black', label='Training data')
test_exp_line = mlines.Line2D([], [], color='black', marker='o', linestyle='None',
                          markersize=5, markerfacecolor='none', markeredgecolor='black', label='Testing data')
model_pred_line = mlines.Line2D([], [], color=clr[0], marker='None', linestyle='-',
                          label='Model prediction')
pred_uncert_patch = mpatches.Patch(color=clr[0], alpha=0.15, label='Prediction uncertainty')

fig.legend(handles=[train_exp_line, test_exp_line, model_pred_line, pred_uncert_patch],
           loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.3), fontsize=16)

os.makedirs(f"output/{outFile_name}/plots", exist_ok=True)
plt.savefig(f"output/{outFile_name}/plots/density_T_grid_{epoch}.png", bbox_inches='tight', dpi=300)
