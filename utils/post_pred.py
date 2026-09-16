from cProfile import label
import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from utils.utils import *

fontsize = '18'
# clr = ['r','g','b','k','c','m','y','o']
clr = ['#4DA6FF','g','b','k','c','m','y','o']

def get_local_plot(ax1, Data_time, Datat, Data_exp, idx_list, cases, exp=True):
    # ax2=ax1.twinx()

    i = 0
    l = len(Datat)
    for case in cases:
        for idx in idx_list:
            ax1.plot(Data_time[:l],   Datat[:l,case,idx[0],idx[1]],      clr[i], label=str(case)+'_'+str(idx[0])+'_'+str(idx[1])+'_'+'pred')
            if exp:
                ax1.plot(Data_time[:l],Data_exp[:l,case,idx[0],idx[1]], '--'+clr[i], label=str(case)+'_'+str(idx[0])+'_'+str(idx[1])+'_'+'target')
            i += 1
    return ax1

def get_local_plot_var(ax1, Data_time, Datat, Data_var, idx_list, cases):
    # ax2=ax1.twinx()
    std_ord = 3

    i = 0
    l = len(Datat)
    for case in cases:
        for idx in idx_list:
            ax1.fill_between(Data_time[:l], 
            Datat[:l,case,idx[0],idx[1]]-std_ord*Data_var[:l,case,idx[0],idx[1]], 
            Datat[:l,case,idx[0],idx[1]]+std_ord*Data_var[:l,case,idx[0],idx[1]], color=clr[i], alpha=.15)
            i += 1
    return ax1

def get_global_plot(ax1, Data_time, Datat, Data_exp, cases, trgt_idx):
    # ax2=ax1.twinx()

    plt.rcParams['font.size'] = fontsize
    l = len(Datat)
    for i,case in enumerate(cases):
        ax1.plot(Data_time[:l],Datat[:,case],clr[2])
        ax1.plot(Data_time[:l],Data_exp[0][:l,case],'--'+clr[2])
        ax1.plot(Data_time[trgt_idx],Data_exp[1][:l,case][trgt_idx],'o'+clr[2], markersize=10)
    ax1.set_xlabel("Time, hrs")
    ax1.set_ylabel("Mass, kg")
    return ax1

def get_global_plot_var(ax1, Data_time, Datat, Data_var, cases):
    # ax2=ax1.twinx()
    std_ord=3

    plt.rcParams['font.size'] = fontsize
    l = len(Datat)
    for i,case in enumerate(cases):
        for j in range(Datat.shape[-1]):
            ax1.fill_between(Data_time[:l], 
            Datat[:l,case,j]-std_ord*Data_var[:l,case,j], 
            Datat[:l,case,j]+std_ord*Data_var[:l,case,j], color=clr[2], alpha=.15)
    return ax1

def plot_pred_withtime(epoch, args, Datat, Data_exp, idx_list, cases=[0], Var_name=''):
    
    plt.close("all")
    fig, ax = plt.subplots()
    ax = get_local_plot(ax, Datat['time'], Datat[Var_name], Data_exp[Var_name], idx_list, cases)
    plt.savefig(args['plot_dir']+"/"+Var_name+"_time.png")


def plot_glob_pred(epoch, args, Datat, Data_exp, trgt_idx, replace=False):
    plt.close("all")
    fig, ax = plt.subplots()
    ax = get_global_plot(ax, Datat['time'], Datat['Mass'], (Data_exp['Mass'], Data_exp['Mass_obs']), [0], trgt_idx)
    plt.savefig(args['plot_dir']+'/prediction/por_den_time_epoch'+str(epoch)+'.png')
    if replace:
        plt.savefig(args['plot_dir']+'/por_den_time.png')


def plot_pred_ExpObs_ND(epoch, args, params, Datamt, Data_exp,num_cases, replace=False, hide=False):
    # idx_list = [(args['nx'],0), (round(args['nx']/2), round(args['nz']/2))]
    idx_list = [(args['nx'],0)]#, (round(args['nx']/2), round(args['nz']/2))]
    std_ord = 3

    D_rho_unit = 1e18
    k_g_unit = 1e18
    grain_unit = 1e9
    density_unit = 100 #1e-3
    temperature_unit = -273
    Datamt_plot = Datamt.copy()
    Datamt_plot['D_rho']   *= D_rho_unit
    Datamt_plot['k_g']     *= k_g_unit
    Datamt_plot['grain']   *= grain_unit
    Datamt_plot['density'] *= density_unit

    mu  = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), Datamt_plot)
    std = jax.tree_util.tree_map(lambda x: jnp.std(x, axis=0),  Datamt_plot)
    cases = jnp.arange(min(len(Data_exp['case_list']), num_cases))
    # cases = cases.at[-1].set(-1)
    for case in cases:
        plt.close("all")
        plt.rcParams['font.size'] = fontsize
        fig,ax = plt.subplots(2, 3, figsize=(3*5, 2*4))
        
        for i, idx in enumerate(idx_list):
            ax[0,0].plot(mu['time'],mu['D_rho'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[0,0].fill_between(mu['time'], 
                mu['D_rho'][:,case,idx[0],idx[1]]-std_ord*std['D_rho'][:,case,idx[0],idx[1]], 
                mu['D_rho'][:,case,idx[0],idx[1]]+std_ord*std['D_rho'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)

            ax[0,1].plot(mu['time'],mu['SIF'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[0,1].fill_between(mu['time'], 
                mu['SIF'][:,case,idx[0],idx[1]]-std_ord*std['SIF'][:,case,idx[0],idx[1]], 
                mu['SIF'][:,case,idx[0],idx[1]]+std_ord*std['SIF'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)

            ax[0,2].plot(mu['time'],mu['Temperature'][:,case,idx[0],idx[1]]+temperature_unit,clr[i],label=str(idx[0])+'_'+str(idx[1]))

            
            ax[1,0].plot(mu['time'],mu['k_g'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[1,0].fill_between(mu['time'], 
                mu['k_g'][:,case,idx[0],idx[1]]-std_ord*std['k_g'][:,case,idx[0],idx[1]], 
                mu['k_g'][:,case,idx[0],idx[1]]+std_ord*std['k_g'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)
            ax[1,1].plot(mu['time'],mu['grain'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[1,1].fill_between(mu['time'], 
                ((mu['grain'])[:,case,idx[0],idx[1]]-std_ord*(std['grain'])[:,case,idx[0],idx[1]]), 
                ((mu['grain'])[:,case,idx[0],idx[1]]+std_ord*(std['grain'])[:,case,idx[0],idx[1]]), color=clr[i], alpha=.15)
            # ax[1,1].plot(mu['time'],mu['porosity'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            # ax[1,1].fill_between(mu['time'], 
            #     mu['porosity'][:,case,idx[0],idx[1]]-std_ord*std['porosity'][:,case,idx[0],idx[1]], 
            #     mu['porosity'][:,case,idx[0],idx[1]]+std_ord*std['porosity'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)
            
            ax[1,2].plot(mu['time'],mu['density'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[1,2].fill_between(mu['time'], 
                mu['density'][:,case,idx[0],idx[1]]-std_ord*std['density'][:,case,idx[0],idx[1]], 
                mu['density'][:,case,idx[0],idx[1]]+std_ord*std['density'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)
               
        # plot Exp data
        case_name = Data_exp['case_list'][case]
        markersize=10
        ax[1,2].plot(Data_exp[case_name]['rho_t'][:,0],Data_exp[case_name]['rho_t'][:,1]*density_unit,'^'+clr[2],markersize=markersize)
        if 'grain_0' in Data_exp[case_name].keys():
            ax[1,1].plot(Data_exp[case_name]['grain_t'][:,0],Data_exp[case_name]['grain_t'][:,1]*grain_unit,'^'+clr[2],markersize=markersize)

        ax[0,0].set_xlabel('Time, Sec')
        ax[0,1].set_xlabel('Time, Sec')
        ax[0,2].set_xlabel('Time, Sec')
        ax[1,1].set_xlabel('Time, Sec')
        ax[1,1].set_xlabel('Time, Sec')
        ax[1,2].set_xlabel('Time, Sec')
        
        ax[0,0].set_ylabel(r'$D_{\rho}, nm^2$/s')
        ax[0,1].set_ylabel('SIF')
        ax[0,2].set_ylabel('Temperature, C')
        # ax[0,2].set_ylabel('Weights, mg')  
        ax[1,0].set_ylabel(r'$k_{g}, nm^2$/s')
        ax[1,1].set_ylabel('Grain size, nm')
        # ax[1,1].set_ylabel('Porosity')
        # ax[1,2].set_ylabel(r'Density, g/cm$^3$') 
        ax[1,2].set_ylabel(r'Density (%)') 

        plt.tight_layout()
        case_str =  ' T = ' + str(int(mu['Temperature'][-1,case,0,0]+temperature_unit)) +'C | '+'Ramp Rate = ' + str(int(Data_exp[case_name]['ramp_rate']))
        fig.suptitle('epoch = '+str(epoch) +' | '+ case_str, )
        plt.subplots_adjust(top=0.9)
        if args['train_model'] == True:
            plt.savefig(args['pred_dir']+"/pred_time_case"+str(case)+"_epoch"+str(epoch)+".png")
        else:
            plt.savefig(args['val_dir']+"/val_time_case"+str(case)+"_epoch"+str(epoch)+".png")
        if replace:
            plt.savefig(args['plot_dir']+"/pred_time"+str(case)+".png")
            # plt.savefig(args['plot_dir']+"/pred_time.png")

   
def plot_pred_ExpObs_Laha(epoch, args, params, Datamt, Data_exp,num_cases, replace=False, hide=False):
    # idx_list = [(args['nx'],0), (round(args['nx']/2), round(args['nz']/2))]
    idx_list = [(args['nx'],0)]#, (round(args['nx']/2), round(args['nz']/2))]
    std_ord = 3

    time_unit = 1/60
    D_rho_unit = 1e12
    k_g_unit = 1e12
    grain_unit = 1e6
    density_unit = 100
    temperature_unit = -273
    Datamt_plot = Datamt.copy()
    xlabel_str = 'Time, Min'
    Datamt_plot['time']    *= time_unit
    Datamt_plot['D_rho']   *= D_rho_unit
    Datamt_plot['k_g']     *= k_g_unit
    Datamt_plot['grain']   *= grain_unit
    Datamt_plot['density'] *= density_unit

    mu  = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), Datamt_plot)
    std = jax.tree_util.tree_map(lambda x: jnp.std(x, axis=0),  Datamt_plot)
    cases = jnp.arange(min(len(Data_exp['case_list']), num_cases))
    # cases = cases.at[-1].set(-1)
    for case in cases:
        plt.close("all")
        plt.rcParams['font.size'] = fontsize
        fig,ax = plt.subplots(2, 3, figsize=(3*5, 2*4))
        
        for i, idx in enumerate(idx_list):
            ax[0,0].plot(mu['time'],mu['D_rho'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[0,0].fill_between(mu['time'], 
                mu['D_rho'][:,case,idx[0],idx[1]]-std_ord*std['D_rho'][:,case,idx[0],idx[1]], 
                mu['D_rho'][:,case,idx[0],idx[1]]+std_ord*std['D_rho'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)

            ax[0,1].plot(mu['time'],mu['SIF'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[0,1].fill_between(mu['time'], 
                mu['SIF'][:,case,idx[0],idx[1]]-std_ord*std['SIF'][:,case,idx[0],idx[1]], 
                mu['SIF'][:,case,idx[0],idx[1]]+std_ord*std['SIF'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)

            ax[0,2].plot(mu['time'],mu['Temperature'][:,case,idx[0],idx[1]]+temperature_unit,clr[i],label=str(idx[0])+'_'+str(idx[1]))

            
            ax[1,0].plot(mu['time'],mu['k_g'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[1,0].fill_between(mu['time'], 
                mu['k_g'][:,case,idx[0],idx[1]]-std_ord*std['k_g'][:,case,idx[0],idx[1]], 
                mu['k_g'][:,case,idx[0],idx[1]]+std_ord*std['k_g'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)
            ax[1,1].plot(mu['time'],mu['grain'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[1,1].fill_between(mu['time'], 
                ((mu['grain'])[:,case,idx[0],idx[1]]-std_ord*(std['grain'])[:,case,idx[0],idx[1]]), 
                ((mu['grain'])[:,case,idx[0],idx[1]]+std_ord*(std['grain'])[:,case,idx[0],idx[1]]), color=clr[i], alpha=.15)
            # ax[1,1].plot(mu['time'],mu['porosity'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            # ax[1,1].fill_between(mu['time'], 
            #     mu['porosity'][:,case,idx[0],idx[1]]-std_ord*std['porosity'][:,case,idx[0],idx[1]], 
            #     mu['porosity'][:,case,idx[0],idx[1]]+std_ord*std['porosity'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)
            
            ax[1,2].plot(mu['time'],mu['density'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[1,2].fill_between(mu['time'], 
                mu['density'][:,case,idx[0],idx[1]]-std_ord*std['density'][:,case,idx[0],idx[1]], 
                mu['density'][:,case,idx[0],idx[1]]+std_ord*std['density'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)
               
        # plot Exp data
        case_name = Data_exp['case_list'][case]
        markersize=10
        ax[1,2].plot(Data_exp[case_name]['rho_t'][:,0]*time_unit,Data_exp[case_name]['rho_t'][:,1]*density_unit,'^'+clr[2],markersize=markersize)
        if 'grain' in Data_exp[case_name].keys():
            ax[1,1].plot(Data_exp[case_name]['grain_t'][:,0]*time_unit,Data_exp[case_name]['grain_t'][:,1]*grain_unit,'^'+clr[2],markersize=markersize)

        ax[0,0].set_xlabel(xlabel_str)
        ax[0,1].set_xlabel(xlabel_str)
        ax[0,2].set_xlabel(xlabel_str)
        ax[1,0].set_xlabel(xlabel_str)
        ax[1,1].set_xlabel(xlabel_str)
        ax[1,2].set_xlabel(xlabel_str)
        
        ax[0,0].set_ylabel(r'$D_{\rho}\,\mu\mathrm{m}^2/\mathrm{s}$')
        ax[0,1].set_ylabel('SIF')
        ax[0,2].set_ylabel('Temperature, C')
        # ax[0,2].set_ylabel('Weights, mg')  
        ax[1,0].set_ylabel(r'$k_{g}\,\mu\mathrm{m}^2/\mathrm{s}$')
        ax[1,1].set_ylabel('Grain size, $\mu$m')
        # ax[1,1].set_ylabel('Porosity')
        # ax[1,2].set_ylabel(r'Density, g/cm$^3$') 
        ax[1,2].set_ylabel(r'Density (%)') 

        plt.tight_layout()
        case_str =  ' T = ' + str(int(mu['Temperature'][-1,case,0,0]+temperature_unit)) +'C | '+'Ramp Rate = ' + str(int(Data_exp[case_name]['ramp_rate']))
        fig.suptitle('epoch = '+str(epoch) +' | '+ case_str, )
        plt.subplots_adjust(top=0.9)
        if args['train_model'] == True:
            plt.savefig(args['pred_dir']+"/pred_time_case"+str(case)+"_epoch"+str(epoch)+".png")
        else:
            plt.savefig(args['val_dir']+"/val_time_case"+str(case)+"_epoch"+str(epoch)+".png")
        if replace:
            plt.savefig(args['plot_dir']+"/pred_time"+str(case)+".png")
            # plt.savefig(args['plot_dir']+"/pred_time.png")


def plot_pred_ExpObs_Gupta(epoch, args, params, Datamt, Data_exp,num_cases, replace=False, hide=False):
    # idx_list = [(args['nx'],0), (round(args['nx']/2), round(args['nz']/2))]
    idx_list = [(args['nx'],0)]#, (round(args['nx']/2), round(args['nz']/2))]
    std_ord = 3

    time_unit = 1/60
    D_rho_unit = 1e12
    k_g_unit = 1e12
    grain_unit = 1e6
    density_unit = 100
    temperature_unit = -273
    Datamt_plot = Datamt.copy()
    xlabel_str = 'Time, Min'
    Datamt_plot['time']    *= time_unit
    Datamt_plot['D_rho']   *= D_rho_unit
    Datamt_plot['k_g']     *= k_g_unit
    Datamt_plot['grain']   *= grain_unit
    Datamt_plot['density'] *= density_unit

    mu  = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), Datamt_plot)
    std = jax.tree_util.tree_map(lambda x: jnp.std(x, axis=0),  Datamt_plot)
    cases = jnp.arange(min(len(Data_exp['case_list']), num_cases))
    # cases = cases.at[-1].set(-1)
    for case in cases:
        plt.close("all")
        plt.rcParams['font.size'] = fontsize
        fig,ax = plt.subplots(2, 3, figsize=(3*5, 2*4))
        
        for i, idx in enumerate(idx_list):
            ax[0,0].semilogx(mu['time'],mu['D_rho'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[0,0].fill_between(mu['time'], 
                mu['D_rho'][:,case,idx[0],idx[1]]-std_ord*std['D_rho'][:,case,idx[0],idx[1]], 
                mu['D_rho'][:,case,idx[0],idx[1]]+std_ord*std['D_rho'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)

            ax[0,1].semilogx(mu['time'],mu['SIF'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[0,1].fill_between(mu['time'], 
                mu['SIF'][:,case,idx[0],idx[1]]-std_ord*std['SIF'][:,case,idx[0],idx[1]], 
                mu['SIF'][:,case,idx[0],idx[1]]+std_ord*std['SIF'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)

            ax[0,2].semilogx(mu['time'],mu['Temperature'][:,case,idx[0],idx[1]]+temperature_unit,clr[i],label=str(idx[0])+'_'+str(idx[1]))

            
            ax[1,0].semilogx(mu['time'],mu['k_g'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[1,0].fill_between(mu['time'], 
                mu['k_g'][:,case,idx[0],idx[1]]-std_ord*std['k_g'][:,case,idx[0],idx[1]], 
                mu['k_g'][:,case,idx[0],idx[1]]+std_ord*std['k_g'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)
            ax[1,1].semilogx(mu['time'],mu['grain'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[1,1].fill_between(mu['time'], 
                ((mu['grain'])[:,case,idx[0],idx[1]]-std_ord*(std['grain'])[:,case,idx[0],idx[1]]), 
                ((mu['grain'])[:,case,idx[0],idx[1]]+std_ord*(std['grain'])[:,case,idx[0],idx[1]]), color=clr[i], alpha=.15)
            ax[1,2].semilogx(mu['time'],mu['density'][:,case,idx[0],idx[1]],clr[i],label=str(idx[0])+'_'+str(idx[1]))
            ax[1,2].fill_between(mu['time'], 
                mu['density'][:,case,idx[0],idx[1]]-std_ord*std['density'][:,case,idx[0],idx[1]], 
                mu['density'][:,case,idx[0],idx[1]]+std_ord*std['density'][:,case,idx[0],idx[1]], color=clr[i], alpha=.15)
               
        # plot Exp data
        case_name = Data_exp['case_list'][case]
        markersize=10
        ax[1,2].semilogx(Data_exp[case_name]['rho_t'][:,0]*time_unit,Data_exp[case_name]['rho_t'][:,1]*density_unit,'^'+clr[2],markersize=markersize)
        if 'grain' in Data_exp[case_name].keys():
            ax[1,1].semilogx(Data_exp[case_name]['grain_t'][:,0]*time_unit,Data_exp[case_name]['grain_t'][:,1]*grain_unit,'^'+clr[2],markersize=markersize)

        ax[0,0].set_xlabel(xlabel_str)
        ax[0,1].set_xlabel(xlabel_str)
        ax[0,2].set_xlabel(xlabel_str)
        ax[1,0].set_xlabel(xlabel_str)
        ax[1,1].set_xlabel(xlabel_str)
        ax[1,2].set_xlabel(xlabel_str)
        
        ax[0,0].set_ylabel(r'$D_{\rho}\,\mu\mathrm{m}^2/\mathrm{s}$')
        ax[0,1].set_ylabel('SIF')
        ax[0,2].set_ylabel('Temperature, C')
        # ax[0,2].set_ylabel('Weights, mg')  
        ax[1,0].set_ylabel(r'$k_{g}\,\mu\mathrm{m}^2/\mathrm{s}$')
        ax[1,1].set_ylabel('Grain size, $\mu$m')
        # ax[1,1].set_ylabel('Porosity')
        # ax[1,2].set_ylabel(r'Density, g/cm$^3$') 
        ax[1,2].set_ylabel(r'Density (%)') 

        plt.tight_layout()
        case_str =  ' T = ' + str(int(mu['Temperature'][-1,case,0,0]+temperature_unit)) +'C | '+'Ramp Rate = ' + str(int(Data_exp[case_name]['ramp_rate']))
        fig.suptitle('epoch = '+str(epoch) +' | '+ case_str, )
        plt.subplots_adjust(top=0.9)
        if args['train_model'] == True:
            plt.savefig(args['pred_dir']+"/pred_time_case"+str(case)+"_epoch"+str(epoch)+".png")
        else:
            plt.savefig(args['val_dir']+"/val_time_case"+str(case)+"_epoch"+str(epoch)+".png")
        if replace:
            plt.savefig(args['plot_dir']+"/pred_time"+str(case)+".png")
            # plt.savefig(args['plot_dir']+"/pred_time.png")

def plot_loss(args,n):
    Train_loss_file = open(args['out_dir']+"/Train_loss.txt","r")
    
    lines = Train_loss_file.readlines()
    Train_loss = []
    
    for line in lines:
        sline = line.strip()
        sline = sline.split('\t')
        sline = [int(sline[0])]+[float(sline[i]) for i in range(1,len(sline))]
        Train_loss.append(sline)
    Train_loss = jnp.array(Train_loss)

    plt.close('all')
    fig, ax = plt.subplots(1, 2, figsize=(2*5, 1*4))
    for i,ni in enumerate(n):
        ax[0].plot(Train_loss[:,ni+1],clr[i])
        ax[1].plot(jnp.log(Train_loss[:,ni+1]),clr[i])
    plt.xlabel("no. of epochs")
    ax[0].set_ylabel("Loss")
    ax[1].set_ylabel("log(Loss)")
    plt.savefig(args['plot_dir']+'/Loss.png')