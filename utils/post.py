import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import shutil
import os, errno
from utils.utils import printProgressBar


def plot_2D(args,Data,tsteps,case=0, Var_name='porosity'):
    '''
    Plots several timesteps
    '''
    # Create figure
    mpl.rcParams['font.family'] = ['serif'] # default is sans-serif
    mpl.rc('text', usetex=False)

    pred_dir = args['plot_dir']+"/"+ Var_name
    idx = [round(args['nx']/2), round(args['ny']/2), round(args['nz']/2)]

    try:
        shutil.rmtree(pred_dir)
    except:
        print(Var_name+"directory not deleted")

    try:
        os.makedirs(pred_dir)
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise

    for i in range(tsteps+1):
        plt.close("all")
        fig, ax = plt.subplots(1, 1, figsize=(0.2*args['nx'], 0.1*args['nz']))
        # fig, ax = plt.subplots(1, 1, figsize=(5,5))
        # timeidx = sum(timemin<(ccc.nmins/tsteps *i))
        timeidx = round(len(Data['time'])/tsteps)*i
        if timeidx >= len(Data['time']):
            timeidx = len(Data['time'])-1
        time = Data['time'][timeidx]
        # ax.set_title(f'time={time:.3f}')

        ax0 = ax
        ax0.axis('off')
        # cmap = 'viridis' if i_ax in [2, 5] else 'plasma'

        vmax = np.max(np.array( Data[Var_name][timeidx,case] ))
        vmin = np.min(np.array( Data[Var_name][timeidx,case] ))
        # vmax = max(ccc.args.thetavalBC)#np.max(np.array( theta[timeidx] ))
        # vmin = min(ccc.args.thetavalBC)#np.min(np.array( theta[timeidx] ))
        cax = ax0.contourf(np.rot90(np.flipud(Data[Var_name][timeidx,case,:,idx[1]]),-1), vmin=vmin, vmax=vmax)

        cbar = plt.colorbar(cax, ax=ax0, fraction=0.046, pad=0.04, 
            format=mpl.ticker.ScalarFormatter(useMathText=True))
        cbar.formatter.set_powerlimits((-2, 2))
        cbar.update_ticks()

        ax0.set_title(f'{Var_name}, time={time:.1f}hrs')
    
        plt.tight_layout()
        plt.savefig(pred_dir + f'/{Var_name}_2D_time={time:.1f}hrs.png', bbox_inches='tight')
        plt.close()
        printProgressBar(i,tsteps,"Plotting "+Var_name)
    

def plot_1D(args,Data,tsteps,case=0, Var_name='porosity', case_ID='0'):
    
    plt.close("all")
    fig, ax = plt.subplots(1, 2, figsize=(12,5))
    idx = [round(args['nx']/2), round(args['nz']/2)]

    if isinstance(tsteps, int):
        for i in range(tsteps+1):
            timeidx = round(len(Data['time'])/tsteps)*i
            if timeidx >= len(Data['time']):
                timeidx = len(Data['time'])-1
            time = Data['time'][timeidx]

            ax[0].plot(Data['grid_x'][:,idx[1]],Data[Var_name][timeidx,case,:,idx[1]], label="t = "+str(time))
            ax[1].plot(Data[Var_name][timeidx,case,idx[0],:], Data['grid_z'][idx[0],:], label="t = "+str(time))

            ax[0].legend()
            ax[1].legend()
            ax[0].set_ylabel(Var_name)
            ax[0].set_xlabel("x, m")
            ax[1].set_xlabel(Var_name)
            ax[1].set_ylabel("z, m")

    plt.tight_layout()
    plt.savefig(args['plot_dir']+"/"+Var_name+case_ID+"_1D.png")
    
def plot_1D_T(args,Data,tsteps,case=0, case_ID='0'):
    
    plt.close("all")
    fig, ax = plt.subplots(3, 2, figsize=(12,15))
    idx = [round(args['nx']/2), round(args['nz']/2)]

    if isinstance(tsteps, int):
        for i in range(tsteps+1):
            timeidx = round(len(Data['time'])/tsteps)*i
            if timeidx >= len(Data['time']):
                timeidx = len(Data['time'])-1
            time = Data['time'][timeidx]

            for i, Var_name in enumerate(['porosity','D_rho']):
            # for i, Var_name in enumerate(['molarity', 'porosity','Deff']):
                ax[i,0].plot(Data['grid_x'][:,idx[1]],Data[Var_name][timeidx,case,:,idx[1]], label="t = "+str(time))
                ax[i,1].plot(Data[Var_name][timeidx,case,idx[0],:], Data['grid_z'][idx[0],:], label="t = "+str(time))
                ax[i,0].legend()
                ax[i,1].legend()
                ax[i,0].set_ylabel(Var_name)
                ax[i,0].set_xlabel("x, m")
                ax[i,1].set_xlabel(Var_name)
                ax[i,1].set_ylabel("z, m")

    plt.tight_layout()
    plt.savefig(args['plot_dir']+"/Var_"+case_ID+"_1D.png")
            
def plot_withtime(args,Data,cases=[0], Var_name=''):
    
    plt.close("all")
    fig, ax1 = plt.subplots()
    idx = [round(args['nx']/2), round(args['nz']/2)]

    ax2=ax1.twinx()
    
    for case in cases:
        if Var_name:
            ax1.plot(Data['time'],Data[Var_name][:,case,idx[0],idx[1]], label=Var_name)
            ax1.set_ylabel(Var_name)
        else:
            ax1.plot(Data['time'],Data['gbl_porosity'][:,case],'r', label='porosity')
            # ax1.plot(Data['time']/3600.,Data['molarity'][:,case,idx[0],idx[1]],'b', label='molarity')
            ax2.plot(Data['time'],Data['Mass'][:,case],'b', label='Mass')
            # ax2.plot(Data['time']/3600.,Data['qMKC'][:,case,-1,idx[1]],'b', label='qMKC surface')
            # ax2.plot(Data['time']/3600.,Data['qMKC'][:,case,0 ,idx[1]],'g', label='qMKC center')
            ax1.set_ylabel('porosity')
            ax2.set_ylabel('Mass, kg')
    
    ax1.legend(bbox_to_anchor=(0.9, 0.6))
    ax2.legend(bbox_to_anchor=(0.9, 0.7))
    ax1.set_xlabel("time, hrs")
    ax2.set_xlabel("time, hrs")
    if Var_name:
        plt.savefig(args['plot_dir']+"/"+Var_name+"_time.png")
    else:
        plt.savefig(args['plot_dir']+"/por_den_time.png")

