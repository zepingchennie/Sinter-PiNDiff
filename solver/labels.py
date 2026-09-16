import jax
import jax.numpy as jnp
import jax.scipy.stats as stats
from jax.scipy.interpolate import RegularGridInterpolator
import pickle
import pandas as pd
import numpy as np


class ND_data():
    def __init__(self, args) -> None:
        ntimes    = int(sum(args['nSec'])/args['dt']) + 1
        self.time = jnp.arange(ntimes)*args['dt']
        pkl_file  = args['in_dir']+"/Exp_data_"+args['ExpData_name']+"/"+str(args['pkl_name'])+".pkl"

        with open(pkl_file, 'rb') as handle:
            Data_Exp = pickle.load(handle)
        print("loading "+args['ExpData_name']+" experimental data")
        # idx = {}
        case_list = []
        for case in Data_Exp.keys():
            if 'train' not in case and 'test' not in case:
                case_list.append(case)
                times = 0
                for key in Data_Exp[case].keys():     
                    if 'time_' in key:
                        times += 1   
                # Mass and time
                Mass_t = []
                rho_t = []
                error_rho_t = []
                Mass0   = float(Data_Exp[case]['mass_0'])
                rho0    = float(Data_Exp[case]['rho_0'])
                Mass_t.append([0, Mass0, 1,0])
                rho_t.append([0, rho0, 1,0])
                error_rho_t.append([0, 0.048, 1,0])
                if 'grain_0' in Data_Exp[case].keys():
                    grain_t = []
                    error_grain_t = []
                    grain0  = float(Data_Exp[case]['grain_0'])
                    grain_t.append([0, grain0, 1,0])
                    error_grain_t.append([0, 2.e-9, 1,0])

                for time in range(times):
                    time += 1
                    t_exp     = float(Data_Exp[case]['time_'+str(time)])
                    Mass      = float(Data_Exp[case]['mass_'+str(time)])
                    rho       = float(Data_Exp[case]['rho_'+str(time)])
                    error_rho = float(Data_Exp[case]['error_rho_'+str(time)])

                    if t_exp <= args['nSec'][0]:
                        i = int(jnp.floor(t_exp/args['dt']))
                        if t_exp > self.time[i+1]: raise ValueError('increase nhrs')
                        w2 = (t_exp-self.time[i])  /(self.time[i+1]-self.time[i])
                        w1 = (self.time[i+1]-t_exp)/(self.time[i+1]-self.time[i])
                        Mass_t.append([t_exp, Mass, w1,w2])
                        rho_t.append([t_exp, rho, w1,w2])
                        error_rho_t.append([t_exp, error_rho, w1,w2])
                        if f'grain_{time}' in Data_Exp[case].keys():
                            grain = float(Data_Exp[case]['grain_'+str(time)])
                            error_grain = float(Data_Exp[case]['error_grain_'+str(time)])
                            grain_t.append([t_exp, grain, w1,w2])
                            error_grain_t.append([t_exp, error_grain, w1,w2])
                    else:
                        raise ValueError(t_exp,'<',args['nSec'][0],'increase nHrs')
                    
                Data_Exp[case]['Mass_t'] = jnp.array(Mass_t) 
                Data_Exp[case]['rho_t'] = jnp.array(rho_t) 
                Data_Exp[case]['error_rho_t'] = jnp.array(error_rho_t) 
                if 'grain_0' in Data_Exp[case].keys():
                    Data_Exp[case]['grain_t'] = jnp.array(grain_t) 
                    Data_Exp[case]['error_grain_t'] = jnp.array(error_grain_t) 

            
        Data_Exp['case_list'] = case_list
        self.num_case = len(Data_Exp['case_list'])

        self.Data_Exp = Data_Exp
        self.sim_dt = args['dt']
        save_data(args, Data_Exp)


    def err_with_observables(self, params, Datat, Data_Exp):
        err_grain,err_rho = 0,0
        for caseM, caseE in enumerate(Data_Exp.keys()):
            rho_exp   = Data_Exp[caseE]['rho_t'][:,1]
            error_rho_exp   = Data_Exp[caseE]['error_rho_t'][:,1]
            t_sim_idx = jnp.floor(Data_Exp[caseE]['rho_t'][:,0] / self.sim_dt).astype(int)
            w1,w2     = Data_Exp[caseE]['rho_t'][:,2], Data_Exp[caseE]['rho_t'][:,3]
            rho_M = Datat['gbl_density'][:,caseM]
            rho_pred = w1*rho_M[t_sim_idx]\
                     + w2*rho_M[t_sim_idx+1]
            # mse
            err_rho += jnp.mean(jnp.square(rho_exp - rho_pred)) / jnp.mean(jnp.square(rho_exp))

            if 'grain_t' in Data_Exp[caseE].keys():
                grain_exp = Data_Exp[caseE]['grain_t'][:,1]
                error_grain_exp = Data_Exp[caseE]['error_grain_t'][:,1]
                t_sim_idx = jnp.floor(Data_Exp[caseE]['grain_t'][:,0] / self.sim_dt).astype(int)
                w1,w2     = Data_Exp[caseE]['grain_t'][:,2], Data_Exp[caseE]['grain_t'][:,3]
                grain_M   = jnp.mean(Datat['grain'][:,caseM], axis=(1,2))
                grain_pred = w1*grain_M[t_sim_idx]\
                           + w2*grain_M[t_sim_idx+1]
                err_grain += jnp.mean(jnp.square(grain_exp - grain_pred)) / jnp.mean(jnp.square(grain_exp))

        err = err_rho + err_grain
        # err =  err_grain
        return {'err_total':err,'err_grain':err_grain,'err_rho':err_rho}


class Laha_data():
    def __init__(self, args) -> None:
        ntimes    = int(sum(args['nSec'])/args['dt']) + 1
        self.time = jnp.arange(ntimes)*args['dt']
        pkl_file  = args['in_dir']+"/Exp_data_"+args['ExpData_name']+"/"+args['pkl_name']+".pkl"
        with open(pkl_file, 'rb') as handle:
            Data_Exp = pickle.load(handle)
        print("loading "+args['ExpData_name']+" data")
        # self.num_case = len(Data_Exp.keys())
        case_list = []
        for case in Data_Exp.keys():
            if 'train' not in case and 'test' not in case:
                case_list.append(case)
                # Mass and time
                rho_t = []
                grain_t = []
                for idx, t_exp in enumerate(Data_Exp[case]['time_rho']):
                    Data_Exp[case]['x_dopant'] = Data_Exp[case]['mol% CaO']
                    Data_Exp[case]['x_base'] = Data_Exp[case]['mol% ThO2']
                    if t_exp <= args['nSec'][0]:
                        i = int(jnp.floor(t_exp/args['dt']))
                        if t_exp >= self.time[i+1]: raise ValueError('increase nhrs')
                        w2 = (t_exp-self.time[i])  /(self.time[i+1]-self.time[i])
                        w1 = (self.time[i+1]-t_exp)/(self.time[i+1]-self.time[i])
                        rho = float(Data_Exp[case]['rho'][idx])
                        rho_t.append([t_exp, rho, w1,w2])
                    else:
                        raise ValueError(t_exp,'<',args['nSec'][0],'increase nHrs') 
                
                Data_Exp[case]['rho_t'] = jnp.array(rho_t) 
                                
                if 'grain' in Data_Exp[case].keys():
                    for idx, t_exp in enumerate(Data_Exp[case]['time_grain']):
                        if t_exp <= args['nSec'][0]:
                            i = int(jnp.floor(t_exp/args['dt']))
                            if t_exp >= self.time[i+1]: raise ValueError('increase nhrs')
                            w2 = (t_exp-self.time[i])  /(self.time[i+1]-self.time[i])
                            w1 = (self.time[i+1]-t_exp)/(self.time[i+1]-self.time[i])
                            grain = float(Data_Exp[case]['grain'][idx])
                            grain_t.append([t_exp, grain, w1,w2])
                        else:
                            raise ValueError(t_exp,'<',args['nSec'][0],'increase nHrs')       

                if 'grain' in Data_Exp[case].keys():
                    Data_Exp[case]['grain_t'] = jnp.array(grain_t) 

        Data_Exp['case_list'] = case_list
        self.num_case = len(Data_Exp['case_list'])

        self.Data_Exp = Data_Exp
        self.sim_dt = args['dt']
        save_data(args, Data_Exp)


    def err_with_observables(self, params, Datat, Data_Exp):
        err_grain,err_rho = 0,0
        for caseM, caseE in enumerate(Data_Exp.keys()):
            rho_exp   = Data_Exp[caseE]['rho_t'][:,1]
            t_sim_idx = jnp.floor(Data_Exp[caseE]['rho_t'][:,0] / self.sim_dt).astype(int)
            w1,w2     = Data_Exp[caseE]['rho_t'][:,2], Data_Exp[caseE]['rho_t'][:,3]
            rho_M = Datat['gbl_density'][:,caseM]
            rho_pred = w1*rho_M[t_sim_idx]\
                     + w2*rho_M[t_sim_idx+1]
            # mse
            err_rho += jnp.mean(jnp.square(rho_exp - rho_pred)) / jnp.mean(jnp.square(rho_exp))
            # err_rho += jnp.mean(-stats.norm.logpdf(rho_exp,rho_pred, 0.5*jnp.ones_like(rho_exp))) / jnp.mean(jnp.square(rho_exp))

            if 'grain_t' in Data_Exp[caseE].keys():
                grain_exp = Data_Exp[caseE]['grain_t'][:,1]
                t_sim_idx = jnp.floor(Data_Exp[caseE]['grain_t'][:,0] / self.sim_dt).astype(int)
                w1,w2     = Data_Exp[caseE]['grain_t'][:,2], Data_Exp[caseE]['grain_t'][:,3]
                grain_M   = jnp.mean(Datat['grain'][:,caseM], axis=(1,2))
                grain_pred = w1*grain_M[t_sim_idx]\
                           + w2*grain_M[t_sim_idx+1]
                err_grain += jnp.mean(jnp.square(grain_exp - grain_pred)) / jnp.mean(jnp.square(grain_exp))
                # err_grain += jnp.mean(-stats.norm.logpdf(grain_exp,grain_pred, 0.5*jnp.ones_like(grain_exp))) / jnp.mean(jnp.square(grain_exp))

        err = err_rho + err_grain
        # err =  err_grain
        return {'err_total':err,'err_grain':err_grain,'err_rho':err_rho}


class Han_data():
    def __init__(self, args) -> None:
        ntimes    = int(sum(args['nSec'])/args['dt']) + 1
        self.time = jnp.arange(ntimes)*args['dt']
        pkl_file  = args['in_dir']+"/Exp_data_"+args['ExpData_name']+"/"+args['pkl_name']+".pkl"
        with open(pkl_file, 'rb') as handle:
            Data_Exp = pickle.load(handle)
        print("loading "+args['ExpData_name']+" data")
        case_list = []
        for case in Data_Exp.keys():
            if 'cases' not in case:
                Data_Exp[case]['x_dopant'] = Data_Exp[case]['mol% Al']
                Data_Exp[case]['x_base'] = Data_Exp[case]['mol% ZnO']
                case_list.append(case)
                # Mass and time
                rho_t = []
                grain_t = []
                for idx, t_exp in enumerate(Data_Exp[case]['time_rho']):
                    if t_exp <= args['nSec'][0]:
                        i = int(jnp.floor(t_exp/args['dt']))
                        if t_exp >= self.time[i+1]: raise ValueError('increase nhrs')
                        w2 = (t_exp-self.time[i])  /(self.time[i+1]-self.time[i])
                        w1 = (self.time[i+1]-t_exp)/(self.time[i+1]-self.time[i])
                        rho = float(Data_Exp[case]['rho'][idx])
                        rho_t.append([t_exp, rho, w1,w2])
                    else:
                        raise ValueError(t_exp,'<',args['nSec'][0],'increase nHrs') 
                
                Data_Exp[case]['rho_t'] = jnp.array(rho_t) 
                                
                if 'grain' in Data_Exp[case].keys():
                    for idx, t_exp in enumerate(Data_Exp[case]['time_grain']):
                        if t_exp <= args['nSec'][0]:
                            i = int(jnp.floor(t_exp/args['dt']))
                            if t_exp >= self.time[i+1]: raise ValueError('increase nhrs')
                            w2 = (t_exp-self.time[i])  /(self.time[i+1]-self.time[i])
                            w1 = (self.time[i+1]-t_exp)/(self.time[i+1]-self.time[i])
                            grain = float(Data_Exp[case]['grain'][idx])
                            grain_t.append([t_exp, grain, w1,w2])
                        else:
                            raise ValueError(t_exp,'<',args['nSec'][0],'increase nHrs')       

                if 'grain' in Data_Exp[case].keys():
                    Data_Exp[case]['grain_t'] = jnp.array(grain_t) 

        Data_Exp['case_list'] = case_list
        self.num_case = len(Data_Exp['case_list'])

        self.Data_Exp = Data_Exp
        self.sim_dt = args['dt']
        save_data(args, Data_Exp)


    def err_with_observables(self, params, Datat, Data_Exp):
        err_grain,err_rho = 0,0
        for caseM, caseE in enumerate(Data_Exp.keys()):
            rho_exp   = Data_Exp[caseE]['rho_t'][:,1]
            t_sim_idx = jnp.floor(Data_Exp[caseE]['rho_t'][:,0] / self.sim_dt).astype(int)
            w1,w2     = Data_Exp[caseE]['rho_t'][:,2], Data_Exp[caseE]['rho_t'][:,3]
            rho_M = Datat['gbl_density'][:,caseM]
            rho_pred = w1*rho_M[t_sim_idx]\
                     + w2*rho_M[t_sim_idx+1]
            # mse
            err_rho += jnp.mean(jnp.square(rho_exp - rho_pred)) / jnp.mean(jnp.square(rho_exp))
            # err_rho += jnp.mean(-stats.norm.logpdf(rho_exp,rho_pred, 0.5*jnp.ones_like(rho_exp))) / jnp.mean(jnp.square(rho_exp))

            if 'grain_t' in Data_Exp[caseE].keys():
                grain_exp = Data_Exp[caseE]['grain_t'][:,1]
                t_sim_idx = jnp.floor(Data_Exp[caseE]['grain_t'][:,0] / self.sim_dt).astype(int)
                w1,w2     = Data_Exp[caseE]['grain_t'][:,2], Data_Exp[caseE]['grain_t'][:,3]
                grain_M   = jnp.mean(Datat['grain'][:,caseM], axis=(1,2))
                grain_pred = w1*grain_M[t_sim_idx]\
                           + w2*grain_M[t_sim_idx+1]
                err_grain += jnp.mean(jnp.square(grain_exp - grain_pred)) / jnp.mean(jnp.square(grain_exp))
                # err_grain += jnp.mean(-stats.norm.logpdf(grain_exp,grain_pred, 0.5*jnp.ones_like(grain_exp))) / jnp.mean(jnp.square(grain_exp))

        err = err_rho + err_grain
        # err =  err_grain
        return {'err_total':err,'err_grain':err_grain,'err_rho':err_rho}

class Gupta_data():
    def __init__(self, args) -> None:
        ntimes    = int(sum(args['nSec'])/args['dt']) + 1
        self.time = jnp.arange(ntimes)*args['dt']
        pkl_file  = args['in_dir']+"/Exp_data_"+args['ExpData_name']+"/"+args['pkl_name']+".pkl"
        with open(pkl_file, 'rb') as handle:
            Data_Exp = pickle.load(handle)
        print("loading "+args['ExpData_name']+" data")
        case_list = []
        for case in Data_Exp.keys():
            if 'cases' not in case:
                Data_Exp[case]['x_dopant'] = 0
                Data_Exp[case]['x_base'] = Data_Exp[case]['mol% MgO']
                case_list.append(case)
                # Mass and time
                rho_t = []
                grain_t = []
                for idx, t_exp in enumerate(Data_Exp[case]['time_rho']):
                    if t_exp <= args['nSec'][0]:
                        i = int(jnp.floor(t_exp/args['dt']))
                        if t_exp >= self.time[i+1]: raise ValueError('increase nhrs')
                        w2 = (t_exp-self.time[i])  /(self.time[i+1]-self.time[i])
                        w1 = (self.time[i+1]-t_exp)/(self.time[i+1]-self.time[i])
                        rho = float(Data_Exp[case]['rho'][idx])
                        rho_t.append([t_exp, rho, w1,w2])
                    else:
                        raise ValueError(t_exp,'<',args['nSec'][0],'increase nHrs') 
                
                Data_Exp[case]['rho_t'] = jnp.array(rho_t) 
                                
                if 'grain' in Data_Exp[case].keys():
                    for idx, t_exp in enumerate(Data_Exp[case]['time_grain']):
                        if t_exp <= args['nSec'][0]:
                            i = int(jnp.floor(t_exp/args['dt']))
                            if t_exp >= self.time[i+1]: raise ValueError('increase nhrs')
                            w2 = (t_exp-self.time[i])  /(self.time[i+1]-self.time[i])
                            w1 = (self.time[i+1]-t_exp)/(self.time[i+1]-self.time[i])
                            grain = float(Data_Exp[case]['grain'][idx])
                            grain_t.append([t_exp, grain, w1,w2])
                        else:
                            raise ValueError(t_exp,'<',args['nSec'][0],'increase nHrs')       

                if 'grain' in Data_Exp[case].keys():
                    Data_Exp[case]['grain_t'] = jnp.array(grain_t) 

        Data_Exp['case_list'] = case_list
        self.num_case = len(Data_Exp['case_list'])

        self.Data_Exp = Data_Exp
        self.sim_dt = args['dt']
        save_data(args, Data_Exp)


    def err_with_observables(self, params, Datat, Data_Exp):
        err_grain,err_rho = 0,0
        for caseM, caseE in enumerate(Data_Exp.keys()):
            rho_exp   = Data_Exp[caseE]['rho_t'][:,1]
            t_sim_idx = jnp.floor(Data_Exp[caseE]['rho_t'][:,0] / self.sim_dt).astype(int)
            w1,w2     = Data_Exp[caseE]['rho_t'][:,2], Data_Exp[caseE]['rho_t'][:,3]
            rho_M = Datat['gbl_density'][:,caseM]
            rho_pred = w1*rho_M[t_sim_idx]\
                     + w2*rho_M[t_sim_idx+1]
            # mse
            err_rho += jnp.mean(jnp.square(rho_exp - rho_pred)) / jnp.mean(jnp.square(rho_exp))
            # err_rho += jnp.mean(-stats.norm.logpdf(rho_exp,rho_pred, 0.5*jnp.ones_like(rho_exp))) / jnp.mean(jnp.square(rho_exp))

            if 'grain_t' in Data_Exp[caseE].keys():
                grain_exp = Data_Exp[caseE]['grain_t'][:,1]
                t_sim_idx = jnp.floor(Data_Exp[caseE]['grain_t'][:,0] / self.sim_dt).astype(int)
                w1,w2     = Data_Exp[caseE]['grain_t'][:,2], Data_Exp[caseE]['grain_t'][:,3]
                grain_M   = jnp.mean(Datat['grain'][:,caseM], axis=(1,2))
                grain_pred = w1*grain_M[t_sim_idx]\
                           + w2*grain_M[t_sim_idx+1]
                err_grain += jnp.mean(jnp.square(grain_exp - grain_pred)) / jnp.mean(jnp.square(grain_exp))
                # err_grain += jnp.mean(-stats.norm.logpdf(grain_exp,grain_pred, 0.5*jnp.ones_like(grain_exp))) / jnp.mean(jnp.square(grain_exp))

        err = err_rho + err_grain
        # err =  err_grain
        return {'err_total':err,'err_grain':err_grain,'err_rho':err_rho}

def save_data(args, Data_Exp):
    if args['train_model'] is True:
        name="data_train"
    else:
        name="data_test"
    print("Saving Data")
    path = args['out_dir']+"/checkpoints/"+name+".hdf5"
    with open(path, 'wb') as file:
        pickle.dump(Data_Exp, file)



class label_data_n_loss():

    def __init__(self, args) -> None:
        assert(args['ExpData_name'] != False), 'Either specify ExpData_name or change load_syn_data to True in setup file'
        if 'ND' in args['ExpData_name']:
            self.instance = ND_data(args)
        if 'Laha' in args['ExpData_name']:
            self.instance = Laha_data(args)
        if 'Han' in args['ExpData_name']:
            self.instance = Han_data(args)
        if 'Gupta' in args['ExpData_name']:
            self.instance = Gupta_data(args)
        # self.trgt_idx = self.instance.trgt_idx
        
    def load_data(self):
        return self.instance.Data_Exp

    def err_with_observables(self, *args):
        return self.instance.err_with_observables(*args)