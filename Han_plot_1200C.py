import pickle
import sys
import jax
import jax.numpy as jnp
from jax.scipy.interpolate import RegularGridInterpolator
import matplotlib.pyplot as plt
import os
import numpy as np
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from utils.utils import PyTree


# usage: python Han_plot_1200C.py [output folder, e.g. output_MLP_sweepLR_5k_norm_e1000/Han_lr1e-02_a0.1] [epoch]
outFile_name = sys.argv[1] if len(sys.argv) > 1 else 'output_PiNDiff_Han_D-T-rho-x_k-T-rho_DropRho'
# outFile_name = 'output_MLP_Han_D-T-rho-x_k-T-rho_RhoPrefactor_debug'
# outFile_name = 'output_ResNet_Han_D-T-rho-x_k-T-rho_RhoPrefactor'
epoch = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
train = 0

fontsize = 14
clr = ['#4DA6FF',
        '#F08080',
        '#2ECC71',
        '#9B59B6',
        '#F39C12',
        '#34495E']

def get_local_plot(ax1, Data_time, Datat, idx_list, case,clr=clr):
    i = 0
    l = len(Datat)
    for idx in idx_list:
        ax1.plot(Data_time[:l], Datat[:l,case,idx[0],idx[1]], clr[i], label=str(case)+'_'+str(idx[0])+'_'+str(idx[1])+'_'+'pred')
        i += 1
    return ax1


def get_local_plot_var(ax1, Data_time, Datat, Data_var, idx_list, case,clr=clr):
    std_ord = 3
    i = 0
    l = len(Datat)
    for idx in idx_list:
        ax1.fill_between(Data_time[:l], 
        Datat[:l,case,idx[0],idx[1]]-std_ord*Data_var[:l,case,idx[0],idx[1]], 
        Datat[:l,case,idx[0],idx[1]]+std_ord*Data_var[:l,case,idx[0],idx[1]], color=clr[i], alpha=.15)
        i += 1
    return ax1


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
    
std_ord = 3

time_unit_conv = 1/60
D_rho_unit_conv = 1e18
k_g_unit_conv = 1e18
grain_unit_conv = 1e6
density_unit_conv = 100
temperature_unit_conv = -273
Time_Unit = 'Time, Min'
Temperature_Unit = 'Temperature, C'
Grain_Unit = r'Grain size, $\mu$m'
Density_Unit = 'Density, % T.D.'

Datamt = load_model(outFile_name, epoch,train_test)
Data_Exp = load_data_exp(outFile_name, train_test)
Datamt['time']    *= time_unit_conv
Datamt['D_rho']   *= D_rho_unit_conv
Datamt['k_g']     *= k_g_unit_conv
Datamt['grain']   *= grain_unit_conv
Datamt['density'] *= density_unit_conv
Datamt['Temperature'] += temperature_unit_conv

for case in Data_Exp['case_list']:
    Data_Exp[case]['rho_t'] = Data_Exp[case]['rho_t'].at[:,1].set(Data_Exp[case]['rho_t'][:,1] * density_unit_conv)
    if 'grain_t' in Data_Exp[case].keys():
        Data_Exp[case]['grain_t'] = Data_Exp[case]['grain_t'].at[:,1].set(Data_Exp[case]['grain_t'][:,1] * grain_unit_conv)
        
mu  = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), Datamt)
std = jax.tree_util.tree_map(lambda x: jnp.std(x, axis=0),  Datamt)

args={}
args['nx'] = Datamt['porosity'].shape[-2]
args['nz'] = Datamt['porosity'].shape[-1]

x_al = mu['x_dopant'][-1, :, 0, 0]
temp = mu['Temperature'][-1, :, 0, 0]

# Extract cases with Temperature ~ 1200
case_indices_1200 = jnp.where(jnp.abs(temp - 1200) < 1e-3)[0]
x_al_1200 = x_al[case_indices_1200]
sort_idx = jnp.argsort(x_al_1200)
case_sort = case_indices_1200[sort_idx]

# Combined Plots
label_size = 16

idx_list = [(mu['density'].shape[2], 0)]
num_cases = len(case_sort)
per_row = num_cases
per_column = 2

plt.close("all")
plt.rcParams['font.size'] = fontsize

fig, axes = plt.subplots(
    per_column, per_row, 
    figsize=(3 * per_row, 6), 
    gridspec_kw={'wspace': 0, 'hspace': 0.06},
    sharey='row', 
    sharex=True
)

if num_cases == 1:
    axes = np.array([[axes[0]], [axes[1]]])

for i in range(num_cases):
    case = case_sort[i]
    
    # --- Density Plot (Row 0) ---
    ax_den = axes[0, i]
    ax_den = get_local_plot(ax_den, mu['time'], mu['density'], idx_list, case, [clr[0]])
    ax_den = get_local_plot_var(ax_den, mu['time'], mu['density'], std['density'], idx_list, case, [clr[0]])   
    
    case_name = Data_Exp['case_list'][case]
    if 'cases_train' in Data_Exp and case_name in Data_Exp['cases_train']:
        markerfacecolor = 'black'
        train_test_str = 'TRAIN'
    else:
        markerfacecolor = 'none'
        train_test_str = 'TEST'

    ax_den.plot(Data_Exp[case_name]['rho_t'][:, 0] * time_unit_conv, 
            Data_Exp[case_name]['rho_t'][:, 1], marker='o', markerfacecolor=markerfacecolor, markeredgecolor='black', linestyle='None', markersize=7)
    
    x_al_val = float(mu['x_dopant'][-1, case, 0, 0])
    if x_al_val.is_integer() or x_al_val == 0.0:
        title_str = f"{int(x_al_val)}"
    else:
        title_str = f"{x_al_val:.2f}"
        
    ax_den.set_title(title_str, fontsize=label_size)

    if i != 0:
        ax_den.tick_params(left=False, labelleft=False)
    # ax_den.set_xticks([]) 

    # --- Grain Plot (Row 1) ---
    ax_grain = axes[1, i]
    ax_grain = get_local_plot(ax_grain, mu['time'], mu['grain'], idx_list, case, [clr[1]])
    ax_grain = get_local_plot_var(ax_grain, mu['time'], mu['grain'], std['grain'], idx_list, case, [clr[1]])   

    if 'grain_t' in Data_Exp[case_name].keys():
        ax_grain.plot(Data_Exp[case_name]['grain_t'][:, 0] * time_unit_conv, 
                Data_Exp[case_name]['grain_t'][:, 1], marker='o', markerfacecolor=markerfacecolor, markeredgecolor='black', linestyle='None', markersize=6)
    
    if i != 0:
        ax_grain.tick_params(left=False, labelleft=False)

fig.supxlabel(Time_Unit, fontsize=label_size)
axes[0, 0].set_ylabel(Density_Unit, fontsize=label_size)
axes[1, 0].set_ylabel(Grain_Unit, fontsize=label_size)
fig.suptitle(r"$x_{Al}$, mol%", fontsize=label_size, y=0.98)

train_exp_line = mlines.Line2D([], [], color='black', marker='o', linestyle='None',
                          markersize=5, markerfacecolor='black', label='Training data')
test_exp_line = mlines.Line2D([], [], color='black', marker='o', linestyle='None',
                          markersize=5, markerfacecolor='none', markeredgecolor='black', label='Testing data')
model_pred_line = mlines.Line2D([], [], color='black', marker='None', linestyle='-',
                          label='Model prediction')
pred_uncert_patch = mpatches.Patch(color='black', alpha=0.15, label='Prediction uncertainty')

fig.legend(handles=[train_exp_line, test_exp_line, model_pred_line, pred_uncert_patch],
           loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.1), fontsize=label_size)

os.makedirs(f"output/{outFile_name}/plots", exist_ok=True)
if train == 1:
    plt.savefig(f"output/{outFile_name}/plots/density_grain_grid_train_{epoch}.png", bbox_inches='tight', dpi=300)
else:
    plt.savefig(f"output/{outFile_name}/plots/density_grain_grid_test_{epoch}.png", bbox_inches='tight', dpi=300)
