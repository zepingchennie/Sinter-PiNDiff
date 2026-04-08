import numpy as np
import jax
import matplotlib as mpl
import matplotlib.pyplot as plt
import shutil
import os, errno
from utils.utils import printProgressBar

fontsize = '14'
clr = ['r','g','b','k','c','m','y','o']

def plot_valid_molarity(args,Data,tsteps=[0,240,480,800], Var_name='molarity'):
    
    Molarity_000 = open("Wei_Model_validation/Molarity_0.txt","r")
    Molarity_240 = open("Wei_Model_validation/Molarity_240.txt","r")
    Molarity_480 = open("Wei_Model_validation/Molarity_480.txt","r")
    Molarity_800 = open("Wei_Model_validation/Molarity_800.txt","r")

    lines = Molarity_000.readlines()
    Molarity_000 = []
    for idx, line in enumerate(lines):
        sline = line.strip()
        sline = sline.split(',')
        Molarity_000.append([float(sline[0]), float(sline[1])])
    Molarity_000 = np.array(Molarity_000)
    
    lines = Molarity_240.readlines()
    Molarity_240 = []
    for idx, line in enumerate(lines):
        sline = line.strip()
        sline = sline.split(',')
        Molarity_240.append([float(sline[0]), float(sline[1])])
    Molarity_240 = np.array(Molarity_240)
    
    lines = Molarity_480.readlines()
    Molarity_480 = []
    for idx, line in enumerate(lines):
        sline = line.strip()
        sline = sline.split(',')
        Molarity_480.append([float(sline[0]), float(sline[1])])
    Molarity_480 = np.array(Molarity_480)
    
    lines = Molarity_800.readlines()
    Molarity_800 = []
    for idx, line in enumerate(lines):
        sline = line.strip()
        sline = sline.split(',')
        Molarity_800.append([float(sline[0]), float(sline[1])])
    Molarity_800 = np.array(Molarity_800)
    
    case = 0

    plt.close("all")
    fig, ax = plt.subplots()

    for i, timep in enumerate(tsteps):
        timeidx = timep//args['dt']
        if timeidx >= len(Data['time']):
            timeidx = len(Data['time'])-1
        time = Data['time'][timeidx]

        ax.plot(Data['grid_z'][0,:],Data[Var_name][timeidx,case,0,:], clr[i], label="t = "+str(time))
    
    ax.plot(Molarity_000[:,0]-0.2, Molarity_000[:,1],'--'+clr[0])
    ax.plot(Molarity_240[:,0]-0.2, Molarity_240[:,1],'--'+clr[1])
    ax.plot(Molarity_480[:,0]-0.2, Molarity_480[:,1],'--'+clr[2])
    ax.plot(Molarity_800[:,0]-0.2, Molarity_800[:,1],'--'+clr[3])

    ax.legend()
    ax.set_ylabel(Var_name)
    ax.set_xlabel("z, mm")
    plt.savefig(args['plot_dir']+"/Molarity_validation_1D.png")


def plot_valid_porosity(args,Data, Var_name='porosity'):
    
    Porosity_num = open("Wei_Model_validation/Porosity.txt","r")
    Porosity_exp = open("Wei_Model_validation/Porosity_exp.txt","r")

    lines = Porosity_num.readlines()
    Porosity_num = []
    for idx, line in enumerate(lines):
        sline = line.strip()
        sline = sline.split(',')
        Porosity_num.append([float(sline[0]), float(sline[1])])
    Porosity_num = np.array(Porosity_num)
    
    lines = Porosity_exp.readlines()
    Porosity_exp = []
    for idx, line in enumerate(lines):
        sline = line.strip()
        sline = sline.split(',')
        Porosity_exp.append([float(sline[0]), float(sline[1])])
    Porosity_exp = np.array(Porosity_exp)
    
    case = 0

    plt.close("all")
    fig, ax = plt.subplots()

    ax.plot(Data['time'],Data['gbl_porosity'][:,case],'r', label='porosity')
    ax.plot(Porosity_num[:,0], Porosity_num[:,1],'--')
    ax.plot(Porosity_exp[:,0], Porosity_exp[:,1],'d')

    ax.legend()
    ax.set_ylabel(Var_name)
    ax.set_xlabel("time, hrs")
    plt.savefig(args['plot_dir']+"/Porosity_validation_1D.png")
    
def plot_val_Benzinger_Mass(epoch, args, params, Datamt, Data_exp, P_cases, replace=False):
    std_ord = 3
    plt.close("all")
    plt.rcParams['font.size'] = fontsize
    fig,ax = plt.subplots(2, 3, figsize=(3*5, 2*4))

    mu  = jax.tree_util.tree_map(lambda x: jax.numpy.mean(x, axis=0), Datamt)
    std = jax.tree_util.tree_map(lambda x: jax.numpy.std(x, axis=0),  Datamt)
    Ale_std = 0#jnp.mean(params['UQ']['value']['ale'], axis=0)

    plt.close('all')
    for i, p in enumerate(P_cases):
            caseE  = str(p)+'Pa'
            caseM  = i
            M0 = Data_exp[caseE][0,1]
            dmx = (Data_exp[caseE][:,1] - M0) / M0
            dmp = (mu['Mass'] - M0) / M0
            dsp = std['Mass'][:,caseM,0] / M0
            plt.plot(mu['time'],dmp[:,caseM],clr[i])
            plt.fill_between(mu['time'], 
                dmp[:,caseM,0]-std_ord*(dsp+Ale_std), 
                dmp[:,caseM,0]+std_ord*(dsp+Ale_std), color=clr[i], alpha=.15)
            plt.plot(Data_exp[caseE][:,0],dmx,'^'+clr[i])
    plt.xlabel('Time, hrs')
    plt.ylabel(r'$\Delta m/m_0$')
    plt.tight_layout()
    plt.savefig(args['val_dir']+"/M_time_epoch"+str(epoch)+".png")