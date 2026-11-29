"""Per-run diagnostic plots: ensemble mean +- 3 sd of D_rho, k_g, density and grain size over time for the first
cases of a run, with the observations. Train mode writes plots/prediction/pred_time_case<i>_epoch<N>.png, test mode
plots/validation/val_time_case<i>_epoch<N>.png. The paper figures are made by the scripts in analysis/.
"""
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

fontsize = '18'
clr = ['#4DA6FF','g','b','k','c','m','y']   # used: clr[0] model, clr[2] observations

DOPANT_NAME = {'Laha': 'CaO', 'Han': 'Al'}   # MgO (Gupta) is undoped

def dopant_str(args, case_exp):
    """', x = <mol%> mol% <dopant>' for the figure title; '' for undoped systems."""
    name = DOPANT_NAME.get(args.get('ExpData_name'))
    if name is None or 'x_dopant' not in case_exp:
        return ''
    return ', x = {:g} mol% {}'.format(float(case_exp['x_dopant']), name)

def case_time_axis(case_exp, margin=0.05, hours_above=5*3600):
    """Time axis fitted to one case's own observations (the rollout always runs to the material's nSec, which can be
    far past a case's data, e.g. MgO 1650 C: data to 40 min, rollout to 1000 min).
    Returns (t_end [s] = last observed time (density or grain) * (1 + margin), seconds -> plot-unit factor, x label);
    minutes up to `hours_above` seconds, hours beyond."""
    t_last = max(float(case_exp[k][:, 0].max()) for k in ('rho_t', 'grain_t') if k in case_exp and len(case_exp[k]))
    unit, label = (1/60, 'Time, min') if t_last <= hours_above else (1/3600, 'Time, h')
    return t_last * (1 + margin), unit, label

def plot_pred_ExpObs(epoch, args, params, Datamt, Data_exp,num_cases, replace=False):
    """Plot the first num_cases cases of Datamt (fields of shape (members, time, case, nx, nz)) with their
    observations. params is not used. replace=True also writes plots/pred_time<i>.png, overwritten at every call."""
    # grid cell plotted (all cells hold the same state)
    idx_list = [(0,0)]
    std_ord = 3     # band = ensemble mean +- 3 sd

    # plot scales: D_rho [J/s] in 1e-12 J/s, k_g [m^3/s] in um^3/s, grain size in um, density in %
    D_rho_unit = 1e12
    k_g_unit = 1e18
    grain_unit = 1e6
    density_unit = 100
    temperature_unit = -273     # K -> C (the model adds 273 to the hold temperature in C)
    Datamt_plot = Datamt.copy()
    Datamt_plot['D_rho']   *= D_rho_unit
    Datamt_plot['k_g']     *= k_g_unit
    Datamt_plot['grain']   *= grain_unit
    Datamt_plot['density'] *= density_unit

    mu_all  = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), Datamt_plot)
    std_all = jax.tree_util.tree_map(lambda x: jnp.std(x, axis=0),  Datamt_plot)
    cases = jnp.arange(min(len(Data_exp['case_list']), num_cases))
    for case in cases:
        # x-axis fitted to this case's observations: curves cropped (so the y-axes fit the window too), min or h
        case_name = Data_exp['case_list'][case]
        t_end, time_unit, xlabel_str = case_time_axis(Data_exp[case_name])
        n_t = min(int(jnp.searchsorted(mu_all['time'], t_end)) + 1, mu_all['time'].shape[0])
        mu  = {k: v[:n_t] for k, v in mu_all.items()}
        std = {k: v[:n_t] for k, v in std_all.items()}
        mu['time'] = mu['time'] * time_unit

        plt.close("all")
        plt.rcParams['font.size'] = fontsize
        fig,ax = plt.subplots(2, 2, figsize=(2*5, 2*4))

        for i, idx in enumerate(idx_list):
            ax[0,0].plot(mu['time'],mu['D_rho'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[0,0].fill_between(mu['time'],
                mu['D_rho'][:,case,idx[0],idx[1]]-std_ord*std['D_rho'][:,case,idx[0],idx[1]],
                mu['D_rho'][:,case,idx[0],idx[1]]+std_ord*std['D_rho'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)

            ax[1,0].plot(mu['time'],mu['k_g'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[1,0].fill_between(mu['time'],
                mu['k_g'][:,case,idx[0],idx[1]]-std_ord*std['k_g'][:,case,idx[0],idx[1]],
                mu['k_g'][:,case,idx[0],idx[1]]+std_ord*std['k_g'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)
            ax[1,1].plot(mu['time'],mu['grain'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[1,1].fill_between(mu['time'],
                ((mu['grain'])[:,case,idx[0],idx[1]]-std_ord*(std['grain'])[:,case,idx[0],idx[1]]),
                ((mu['grain'])[:,case,idx[0],idx[1]]+std_ord*(std['grain'])[:,case,idx[0],idx[1]]), color=clr[i], alpha=.15)
            ax[0,1].plot(mu['time'],mu['density'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[0,1].fill_between(mu['time'],
                mu['density'][:,case,idx[0],idx[1]]-std_ord*std['density'][:,case,idx[0],idx[1]],
                mu['density'][:,case,idx[0],idx[1]]+std_ord*std['density'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)

        # plot Exp data
        markersize=10
        ax[0,1].plot(Data_exp[case_name]['rho_t'][:,0]*time_unit,Data_exp[case_name]['rho_t'][:,1]*density_unit,'^'+clr[2],markersize=markersize)
        if 'grain' in Data_exp[case_name].keys():
            ax[1,1].plot(Data_exp[case_name]['grain_t'][:,0]*time_unit,Data_exp[case_name]['grain_t'][:,1]*grain_unit,'^'+clr[2],markersize=markersize)

        for a in ax.flat:
            a.set_xlim(-0.04*t_end*time_unit, t_end*time_unit)   # left pad so the t = 0 markers are not cut off
            a.set_xlabel(xlabel_str)

        ax[0,0].set_ylabel(r'$D_{\rho}$, $10^{-12}$ J/s')
        ax[1,0].set_ylabel(r'$k_{g}$, $\mu\mathrm{m}^3/\mathrm{s}$')
        ax[1,1].set_ylabel(r'Grain size, $\mu$m')
        ax[0,1].set_ylabel(r'Density (%)')

        plt.tight_layout()
        case_str =  ' T = ' + str(int(mu['Temperature'][-1,case,0,0]+temperature_unit)) +'C' + dopant_str(args, Data_exp[case_name])
        fig.suptitle('epoch = '+str(epoch) +' | '+ case_str, )
        plt.subplots_adjust(top=0.9)
        if args['train_model'] == True:
            plt.savefig(args['pred_dir']+"/pred_time_case"+str(case)+"_epoch"+str(epoch)+".png")
        else:
            plt.savefig(args['val_dir']+"/val_time_case"+str(case)+"_epoch"+str(epoch)+".png")
        if replace:
            plt.savefig(args['plot_dir']+"/pred_time"+str(case)+".png")
