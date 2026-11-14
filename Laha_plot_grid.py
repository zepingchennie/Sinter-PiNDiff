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


# usage: python Laha_plot_grid.py [output folder, e.g. output_MLP_sweepLR_5k_norm_e1000/Han_lr1e-02_a0.1] [epoch]
outFile_name = sys.argv[1] if len(sys.argv) > 1 else 'output_PiNDiff_Laha_inter1315160p4p_D-T-rho-x_k-T-rho_dt10'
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

def get_global_plot(ax1, Data_time, Datat, Data_exp, cases, trgt_idx):
    plt.rcParams['font.size'] = fontsize
    l = len(Datat)
    for i,case in enumerate(cases):
        ax1.plot(Data_time[:l]/3600.,Datat[:,case],clr[i])
        ax1.plot(Data_time[:l]/3600.,Data_exp[0][:l,case],'--'+clr[i])
        ax1.plot(Data_time[trgt_idx]/3600.,Data_exp[1][:l,case][trgt_idx],'o'+clr[i])
    ax1.set_xlabel("Time, hrs")
    ax1.set_ylabel("Mass, kg")
    return ax1


def find_exp_case(Data_Exp,Temperature,Pressure, P_partial,res_time):
    datamt_case = 0
    for case in Data_Exp.keys():
        T_Exp = Data_Exp[case]['cond']['Temperature']
        P_Exp = Data_Exp[case]['cond']['Pressure']
        P_ethane_Exp = Data_Exp[case]['cond']['P_Ethane']
        P_prop_Exp   = Data_Exp[case]['cond']['P_Propane']
        P_meth_Exp   = Data_Exp[case]['cond']['P_Methane']
        res_time_Exp = Data_Exp[case]['cond']['res_time']

        P_x_e = P_partial[0]
        P_x_p = P_partial[1]
        P_x_m = P_partial[2]

        dT = abs(Temperature - T_Exp)
        dP = abs(Pressure - P_Exp)
        dP_x_e = abs(P_x_e - P_ethane_Exp)
        dP_x_p = abs(P_x_p - P_prop_Exp)
        dP_x_m = abs(P_x_m - P_meth_Exp)
        d_res  = abs(res_time_Exp - res_time)

        lim = 1e-2

        if dT <= lim and dP <= lim and dP_x_e <= lim and dP_x_p <= lim  and dP_x_m <= lim and d_res <= lim:
            datamt_case = case
        if datamt_case != 0:
            break
    if datamt_case == 0:
        print("Did not find case")
        print(Temperature)
        print(Pressure) 
        print(P_partial)
        print(res_time)
    return datamt_case
    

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


def compute_mass_t(mu,Data_Exp,puck):
    ntimes = mu['time'].shape[0]
    dt = mu['time'][1] - mu['time'][0]
    nHrs = mu['time'][-1] / 3600
    time_idx = jnp.arange(ntimes)*dt
    idx = {}
    cycles = 0
    for key in Data_Exp[puck]['cond'].keys():     
        if 'time_' in key:
            cycles += 1
    idx["puck_" + str(puck)] = []
    Mass_t = []
    for time in range(cycles):
        t_exp = float(Data_Exp[puck]['cond']['time_'+str(time)])*3600
        Mass  = float(Data_Exp[puck]['cond']['mass_'+str(time)])
        if t_exp <= nHrs * 3600:
            i = int(t_exp//dt)
            w2 = (t_exp-time_idx[i])  /(time_idx[i+1]-time_idx[i])
            w1 = (time_idx[i+1]-t_exp)/(time_idx[i+1]-time_idx[i])
            Mass_t.append([t_exp/3600, Mass, w1,w2])
            idx["puck_" + str(puck)].append(i)
        else:
            raise ValueError('increase nHrs')
    Data_Exp[puck]['Mass_t'] = jnp.array(Mass_t)

def compute_por_t(args, Datamt, Data_Exp, puck):
    x_dist = jnp.linspace(*args['lx'][0], args['nx'])
    z_dist = jnp.linspace(*args['lz'][0], args['nz'])
    Data_Exp[puck]['cond']['x_idx'] = jnp.argmin(jnp.abs(x_dist - (args['lx'][0][-1] - Data_Exp[puck]['por']['LHS']['dist_from_OD'])))
    Data_Exp[puck]['cond']['z_idx'] = jnp.argmin(jnp.abs(z_dist - (args['lz'][0][1]-args['lz'][0][0])/2))

    data_por = jnp.zeros((args['nx'],args['nz']))
    
    coefficients_LHS = np.polyfit(Data_Exp[puck]['por']['LHS']['Depth'],Data_Exp[puck]['por']['LHS']['Porosity'],2)
    coefficients_RHS = np.polyfit(Data_Exp[puck]['por']['RHS']['Depth'],Data_Exp[puck]['por']['RHS']['Porosity'],2)
    polynomial_LHS, polynomial_RHS = np.poly1d(coefficients_LHS), np.poly1d(coefficients_RHS)
    Data_Exp[puck]['cond']['z_fit_por'] = (polynomial_LHS(z_dist) + polynomial_RHS(z_dist))/2
    z_por = []
    window_LHS = len(Data_Exp[puck]['por']['LHS']['Depth']) // args['nz']
    window_RHS = len(Data_Exp[puck]['por']['RHS']['Depth']) // args['nz']
    LHS_seq = jnp.argsort(jnp.array(Data_Exp[puck]['por']['LHS']['Depth']))
    RHS_seq = jnp.argsort(jnp.array(Data_Exp[puck]['por']['RHS']['Depth']))
    LHS_por_sort = jnp.array(Data_Exp[puck]['por']['LHS']['Porosity'])[LHS_seq]
    RHS_por_sort = jnp.array(Data_Exp[puck]['por']['RHS']['Porosity'])[RHS_seq]
    for i in range(args['nz']):
        z_por.append(jnp.mean((jnp.array([LHS_por_sort[int(max(i-0.5,0)*window_LHS):int((i+0.5)*window_LHS)],
                                            RHS_por_sort[int(max(i-0.5,0)*window_RHS):int((i+0.5)*window_RHS)]]))))
    data_por = data_por.at[Data_Exp[puck]['cond']['x_idx']].set(z_por)
    

    center_depth = args['lx'][0][0] + jnp.array(Data_Exp[puck]['por']['center']['Depth']) 
    center_por = jnp.array([Data_Exp[puck]['por']['center']['Porosity']]).T
    points = (center_depth,center_depth*0)
    interpolate = RegularGridInterpolator(points, center_por, method='nearest')
    x_por = jnp.nan_to_num(interpolate((x_dist,x_dist*0)),0)
    x_por = jnp.flip(jnp.nan_to_num(interpolate((x_dist,x_dist*0)),0))

    mask = x_por>0
    data_por = data_por.at[mask,Data_Exp[puck]['cond']['z_idx']].set(x_por[mask])

    mask   = data_por > 0
    x_idx  = int(jnp.where(mask[:,0]==True)[0])
    z_idx  = int(jnp.where(mask[-1,:]==True)[0])
    plot_t = int(Data_Exp[puck]['Mass_t'][-1,0])
    return plot_t, data_por,x_idx,z_idx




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

T = mu['porosity'].shape[0]          
idxs = np.linspace(0, T-1, 5, dtype=int)
x_cao = mu['x_dopant'][-1, :, 0, 0]
temp = mu['Temperature'][-1, :, 0, 0]

case_sort = jnp.lexsort((x_cao, temp))
T_sort = mu['Temperature'][-1, case_sort, 0, 0].astype(int)
x_cao_sort = mu['x_dopant'][-1, case_sort, 0, 0]

# Density Plots

key = 'density'
label_size = 16

unt_str = Density_Unit
idx_list = [(mu[key].shape[2], 0)]
num_cases = mu[key].shape[1]
unique_x_cao = len(set(round(float(x), 2) for x in x_cao))
per_row = max(1, unique_x_cao)
per_column = num_cases // per_row

if num_cases - per_column * per_row != 0:
    per_column += 1

plt.close("all")
plt.rcParams['font.size'] = fontsize

fig, axes = plt.subplots(
    per_column, per_row, 
    figsize=(3 * per_row, per_column * 3), 
    gridspec_kw={'wspace': 0, 'hspace': 0},
    sharey=True, 
    sharex=True
)
axes = axes.flatten()

for i, ax in enumerate(axes):
    if i >= num_cases:
        ax.set_visible(False)
        continue

    row = i // per_row
    col = i % per_row

    case = case_sort[i]
    ax = get_local_plot(ax, mu['time'], mu[key], idx_list, case)
    ax = get_local_plot_var(ax, mu['time'], mu[key], std[key], idx_list, case)   
    
    case_name = Data_Exp['case_list'][case]
    if 'cases_train' in Data_Exp and case_name in Data_Exp['cases_train']:
        markerfacecolor = 'black'
    else:
        markerfacecolor = 'none'

    ax.plot(Data_Exp[case_name]['rho_t'][:, 0] * time_unit_conv, 
            Data_Exp[case_name]['rho_t'][:, 1], marker='o', markerfacecolor=markerfacecolor, markeredgecolor='black', linestyle='None', markersize=7)
    
    if row == 0:
        x_cao_val = round(float(mu['x_dopant'][-1, case, 0, 0]), 2)
        ax.set_title(f"{x_cao_val}", fontsize=label_size)

    if col != 0:
        ax.tick_params(left =False)

    if col == per_row - 1:
        ax2 = ax.twinx()
        temp_val = int(mu['Temperature'][-1, case, 0, 0])
        ax2.set_ylabel(f"{temp_val}", rotation=90)
        ax2.set_yticks([]) 
        ax.tick_params(left =False)

    if row != per_column - 1:
        ax.tick_params(axis='x', which='both', bottom=False, labelbottom=False)

fig.supxlabel(Time_Unit, fontsize=label_size)
fig.supylabel(unt_str, fontsize=label_size)
fig.suptitle(r"$x_{CaO}$, mol%", fontsize=label_size)

fig.text(1, 0.5, r"Temperature, $^\circ$C", va='center', rotation=90, fontsize=label_size)

train_exp_line = mlines.Line2D([], [], color='black', marker='o', linestyle='None',
                          markersize=5, markerfacecolor='black', label='Training data')
test_exp_line = mlines.Line2D([], [], color='black', marker='o', linestyle='None',
                          markersize=5, markerfacecolor='none', markeredgecolor='black', label='Testing data')
model_pred_line = mlines.Line2D([], [], color=clr[0], marker='None', linestyle='-',
                          label='Model prediction')
pred_uncert_patch = mpatches.Patch(color=clr[0], alpha=0.15, label='Prediction uncertainty')

fig.legend(handles=[train_exp_line, test_exp_line, model_pred_line, pred_uncert_patch],
           loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.04), fontsize=label_size)

plt.tight_layout()
os.makedirs(f"output/{outFile_name}/plots", exist_ok=True)
if train == 1:
    plt.savefig(f"output/{outFile_name}/plots/density_train_{epoch}.png", bbox_inches='tight', dpi=300)
else:
    plt.savefig(f"output/{outFile_name}/plots/density_test_{epoch}.png", bbox_inches='tight', dpi=300)


# Grain Plots
key = 'grain'
label_size = 16

unt_str = Grain_Unit
idx_list = [(mu[key].shape[2], 0)]

case_sort_grain = [case for case in case_sort if 1500 <= int(mu['Temperature'][-1, case, 0, 0]) <= 1600]
num_cases = len(case_sort_grain)

unique_x_cao_grain = len(set(round(float(mu['x_dopant'][-1, case, 0, 0]), 2) for case in case_sort_grain))
per_row = max(1, unique_x_cao_grain)
per_column = num_cases // per_row

if num_cases - per_column * per_row != 0:
    per_column += 1

plt.close("all")
plt.rcParams['font.size'] = fontsize

fig, axes = plt.subplots(
    per_column, per_row, 
    figsize=(3 * per_row, per_column * 3), 
    gridspec_kw={'wspace': 0, 'hspace': 0},
    sharey=True, 
    sharex=True
)
axes = axes.flatten()

for i, ax in enumerate(axes):
    if i >= num_cases:
        ax.set_visible(False)
        continue

    row = i // per_row
    col = i % per_row

    case = case_sort_grain[i]
    ax = get_local_plot(ax, mu['time'], mu[key], idx_list, case,[clr[1]])
    ax = get_local_plot_var(ax, mu['time'], mu[key], std[key], idx_list, case,[clr[1]])   
    
    case_name = Data_Exp['case_list'][case]
    if 'cases_train' in Data_Exp and case_name in Data_Exp['cases_train']:
        markerfacecolor = 'black'
    else:
        markerfacecolor = 'none'

    if 'grain_t' in Data_Exp[case_name].keys():
        ax.plot(Data_Exp[case_name]['grain_t'][:, 0] * time_unit_conv, 
                Data_Exp[case_name]['grain_t'][:, 1], marker='o', markerfacecolor=markerfacecolor, markeredgecolor='black', linestyle='None', markersize=6)
    
    if row == 0:
        x_cao_val = round(float(mu['x_dopant'][-1, case, 0, 0]), 2)
        ax.set_title(f"{x_cao_val}", fontsize=label_size)

    if col != 0:
        ax.tick_params(left =False)

    if col == per_row - 1:
        ax2 = ax.twinx()
        temp_val = int(mu['Temperature'][-1, case, 0, 0])
        ax2.set_ylabel(f"{temp_val}", rotation=90)
        ax2.set_yticks([]) 
        ax.tick_params(left =False)

    if row != per_column - 1:
        ax.tick_params(axis='x', which='both', bottom=False, labelbottom=False)

fig.supxlabel(Time_Unit, fontsize=label_size)
fig.supylabel(unt_str, fontsize=label_size)
fig.suptitle(r"$x_{CaO}$, mol%", fontsize=label_size)

fig.text(1, 0.5, r"Temperature, $^\circ$C", va='center', rotation=90, fontsize=label_size)

train_exp_line = mlines.Line2D([], [], color='black', marker='o', linestyle='None',
                          markersize=5, markerfacecolor='black', label='Training data')
test_exp_line = mlines.Line2D([], [], color='black', marker='o', linestyle='None',
                          markersize=5, markerfacecolor='none', markeredgecolor='black', label='Testing data')
model_pred_line = mlines.Line2D([], [], color=clr[1], marker='None', linestyle='-',
                          label='Model prediction')
pred_uncert_patch = mpatches.Patch(color=clr[1], alpha=0.15, label='Prediction uncertainty')

fig.legend(handles=[train_exp_line, test_exp_line, model_pred_line, pred_uncert_patch],
           loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.05), fontsize=label_size)

plt.tight_layout()

if train == 1:
    plt.savefig(f"output/{outFile_name}/plots/grain_train_{epoch}.png", bbox_inches='tight', dpi=300)
else:
    plt.savefig(f"output/{outFile_name}/plots/grain_test_{epoch}.png", bbox_inches='tight', dpi=300)
