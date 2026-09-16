import jax
import copy, time
import jax.numpy as jnp
import numpy as np
import optax
import pickle
from tqdm import tqdm
from functools import partial
from jax import value_and_grad

from solver.sintering_solver import Sintering_Solver
from solver.multi_sintering_solver import MultiSintering_Solver
from solver.labels import label_data_n_loss
from solver.optimizer import optimize
from utils.utils import PyTree
from utils.post_pred import *
from utils.post import plot_1D
from utils.post_val import plot_valid_molarity, plot_val_Benzinger_Mass
# import matplotlib.pyplot as plt

from utils.jaxinterp2d import interp2d

class Optimizer(MultiSintering_Solver):

    def __init__(self, args,models,opt_fu) -> None:
        MultiSintering_Solver.__init__(self, args,models)
        # label_data_n_loss.__init__(self, args)

        self.models_key = jax.tree_util.tree_map(lambda x: 0, models)
        i, self.var_list = 0, {}
        if args['learn_Para']:
            i, self.var_list[i] = i+1, {'Phy':0,'value':0}
            i, self.var_list[i] = i+1, {'Phy':0,'order':0}
        if args['learn_Nk_g'] or args['learn_ND_rho'] or args['learn_N_SIF']:
            i, self.var_list[i] = i+1, {'NN':0,'value':0}
            i, self.var_list[i] = i+1, {'NN':0,'order':0}
        i, self.var_list[i] = i+1, {'UQ':0,'value':0}

        self.opt_fu = opt_fu
        
        if args['load_syn_data']:
            max_cases = len(args['Temperature']) * len(args['P_partial']) 
            self.plot_pred = jax.tree_util.Partial(plot_pred_SynData, trgt_idx=self.trgt_idx, cases=[-1])#jnp.arange(max_cases))#jnp.arange(len(args['P_partial'])))
        elif 'Honeywell' in args['ExpData_name'] or 'subscale' in args['ExpData_name']:
            self.plot_pred = jax.tree_util.Partial(plot_opt_ExpObs_HW)

    def target_max(self,Datat, Data_IC_BC):
        # Max mass
        target = jnp.mean(Datat['Mass'][:,-1])  # Maximize final mass
        # target_std = jnp.std(Datat['Mass'][:,-1])  # Maximize final mass
        # target -= target_std

        # Min porosity
        # target_1 = -jnp.mean(Datat['porosity'][:,-1,0,1:-1,1:-1])
        # target_2 = (Datat['porosity'][:,-1,0,2:,1:-1] + Datat['porosity'][:,-1,0,:-2,1:-1] -2*Datat['porosity'][:,-1,0,1:-1,1:-1]) / Data_IC_BC['grid_dr'][1:-1,1:-1]**2
        # target_2 += (Datat['porosity'][:,-1,0,1:-1,2:] + Datat['porosity'][:,-1,0,1:-1,:-2] -2*Datat['porosity'][:,-1,0,1:-1,1:-1]) / Data_IC_BC['grid_dz'][1:-1,1:-1]**2
        # target = target_1 #- 1e1*jnp.mean(jnp.abs(target_2))
        
        
        # target = target + (target_1 - 1e-3*jnp.mean(jnp.abs(target_2)))
        return target

    @partial(jax.jit, static_argnums=(0,))
    def pred_fu(self,params, Data_IC_BC):
        # Datat = self.multi_sintering_solver_debug(params, Data_IC_BC)
        Datat = self.multi_sintering_scan(params, Data_IC_BC)

        return Datat

    def loss_fu(self,param_IC_BC,params,argsn,Diff_IC_BC_func):
        Data_IC_BC = Diff_IC_BC_func(param_IC_BC)
        # Datat = self.multi_sintering_solver_debug(params, Data_IC_BC)
        Datat = jax.vmap(self.multi_sintering_scan,in_axes=(PyTree.set_val(params, val=0),PyTree.set_val(Data_IC_BC, val=None)),
                         out_axes=PyTree.set_val(Data_IC_BC['store_keys'], val=0))(params, Data_IC_BC)
        err = -self.target_max(Datat,Data_IC_BC)
        return err, (Datat,err)

    # @partial(jax.jit, static_argnums=(0,7))
    def update_fu(self,param_IC_BC,params,opt_state,mask_ud,argsn,loss_fu):
        
        value, grads = value_and_grad(loss_fu, has_aux=True)(param_IC_BC,params,argsn)
        loss, (Datat,err)  = value 

        update, opt_state = self.opt_fu(grads['para_norm'], opt_state)
        param_IC_BC['para_norm'] = optax.apply_updates(param_IC_BC['para_norm'], update)
        return param_IC_BC, opt_state, loss, Datat, err
    
    def transfer2last_grid(self, Datamt, exp=False):

        Grid = self.get_MultiSintering_grid()

        # interp2di     = jax.tree_util.Partial(interp2d, x,y, xp, yp,zp)
        # interp2D_vmap = jax.vmap(interp2di, in_axes=(None,None,None,None, 0), out_axes=(0))
        Datamt_eg = {'Pore_Sv':0, 'molarity':0, 'porosity':0, 'density':0, 'Deff':0, 'Krxn':0}
        for i in range(len(Grid)-1):
            for var in Datamt_eg.keys():
                interp2di = jax.tree_util.Partial(interp2d, x=Grid[-1]['grid_r'],y=Grid[-1]['grid_z'], xp=Grid[i]['grid_r'][:,0], yp=Grid[i]['grid_z'][0])
                if exp:
                    interp2D_vmap = jax.vmap(jax.vmap(interp2di))
                else:
                    interp2D_vmap = jax.vmap(jax.vmap(jax.vmap(interp2di)))
                Datamt_eg[var] = interp2D_vmap(zp=Datamt[var])
        return Datamt_eg


    def optimize_receipe(self, args,argsn, param_IC_BC_batch,params_IC,opt_state_IC,mask_ud):
        Diff_IC_BC_func   = self.get_IC_BC_func(argsn)
        loss_fu           = jax.tree_util.Partial(self.loss_fu,Diff_IC_BC_func=Diff_IC_BC_func)
        self.update       = jax.jit(jax.tree_util.Partial(self.update_fu, mask_ud=mask_ud,argsn=argsn,loss_fu=loss_fu)) #,Data_exp=Data_exp)
        # self.update       = jax.tree_util.Partial(self.update_fu, mask_ud=mask_ud,argsn=argsn,loss_fu=loss_fu) #,Data_exp=Data_exp)
        # Data_IC_BC        = Diff_IC_BC_func(param_IC_BC)
        # Datat_tree       = PyTree.set_val(Data_IC_BC['store_keys'], val=0)
        # err_tree         = {'E_sol_err':0,'L2_reg':0,'dCdt_err':0,'err_total':0, 'err_mass':0,'err_por':0}
        # params_tree      = PyTree.set_val(params, val=0)
        # p_IC_BC_tree     = PyTree.set_val(param_IC_BC, val=None)
        # opt_state_tree   = PyTree.set_val(opt_state, val=None)
        # self.update_vmap = jax.vmap(_update, in_axes=(p_IC_BC_tree, params_tree,opt_state_tree), out_axes=(p_IC_BC_tree,opt_state_tree,0,Datat_tree,err_tree))

        print('Optimize Model')
        ParaStore_batch = []
        for case,param_IC_BC in enumerate(param_IC_BC_batch):
            params = copy.deepcopy(params_IC)
            opt_state = copy.deepcopy(opt_state_IC)
            TrainLossStore, ParaStore = [],[]
            for epoch in range(1, argsn['nepoch']+1):
                para_dict = param_IC_BC.copy()
                param_IC_BC, opt_state, loss, Datamt, err  = self.update(param_IC_BC,params,opt_state)
                # Constraints
                param_IC_BC['para_norm'] = {k:jnp.clip(param_IC_BC['para_norm'][k], a_min=param_IC_BC['bound'][k][0], a_max=param_IC_BC['bound'][k][1]) for k in param_IC_BC['para_norm']}
                # param_IC_BC['para_norm']['P_P'] = param_IC_BC['para_norm']['P_total'] - param_IC_BC['para_norm']['P_M'] - param_IC_BC['para_norm']['P_E']
                # param_IC_BC['para_norm']['P_E'] = param_IC_BC['para_norm']['P_total'] - param_IC_BC['para_norm']['P_M'] - param_IC_BC['para_norm']['P_P']
                param_IC_BC['para_norm']['P_M'] = param_IC_BC['para_norm']['P_total'] - param_IC_BC['para_norm']['P_E'] - param_IC_BC['para_norm']['P_P']
                # param_IC_BC['para_norm']['P_total'] = param_IC_BC['para_norm']['P_M'] + param_IC_BC['para_norm']['P_E'] - param_IC_BC['para_norm']['P_P']
                param_IC_BC['para_norm'] = {k:jnp.clip(param_IC_BC['para_norm'][k], a_min =param_IC_BC['bound'][k][0], a_max =param_IC_BC['bound'][k][1]) for k in param_IC_BC['para_norm']}
                
                print(case+1,"|",epoch, loss,"|", jnp.mean(Datamt['Mass'][:,-1]),jnp.std(Datamt['Mass'][:,-1])) #,params['U``Q']['value']['ale'])
                TrainLossStore.append(loss)
                para_dict['Mass'] = Datamt['Mass'].copy()
                ParaStore.append(para_dict)
            ParaStore_batch.append(PyTree.stack(ParaStore))
        
        ParaSave = PyTree.stack(ParaStore_batch)
        if jnp.max(Datamt['Error']) > 1e-1: 
            raise ValueError('Error = '+str(jnp.max(Datamt['Error']))+'Increase Gauss-Siedel iteration')
        
        # if epoch%args['save_model_depoch'] == 0 or epoch == argsn['nepoch']-1: 
        #     ParaSave = PyTree.stack(ParaStore)
        #     PyTree.save(ParaSave, path = args['opt_grad_dir'], name="Para")

        #     # self.save_model(args,argsn, params, opt_state, epoch)
        #     # save_dict = {**Datamt, **Data_IC_BC['OptCond']}
        #     # PyTree.save(save_dict, path = args['opt_grad_dir'], name="Datamt_epoch{:d}".format(epoch))
        #     # del save_dict        
        #     self.plot_pred(epoch=epoch, args=args, params=params, Datamt=Datamt, Data_para=(PyTree.stack(ParaStore))


        # Train_loss_file.close()
        # self.save_model(args,argsn, params, opt_state, epoch)
        TrainLossStore = PyTree.stack(TrainLossStore)
        # ParaStore = PyTree.stack(ParaStore)
        PyTree.save(TrainLossStore, path = args['opt_grad_dir'], name="TrainLoss")
        PyTree.save(ParaSave, path = args['opt_grad_dir'], name="Para")
        PyTree.save(Datamt, path = args['opt_grad_dir'], name="Datamt_epoch{:d}".format(epoch))

        # self.plot_pred(epoch=epoch, args=args, params=params, Datamt=Datamt, Data_para=ParaSave)
        return param_IC_BC


    def grid_serach_receipe(self, args,argsn, params):
        '''
        Optimize Temperature, Pressure, P_partial, res_time''
        '''
        print('Optimize Receipe')        
        num = 10

        T_IC     = jnp.linspace(*args['T_bound'],num)
        P_IC     = jnp.linspace(*args['P_bound'],num)
        # P_M_IC   = jnp.linspace(*args['P_M_bound'],num)
        P_E_IC   = jnp.linspace(*args['P_E_bound'],num)
        P_P_IC   = jnp.linspace(*args['P_P_bound'],num)
        res_t_IC = jnp.linspace(*args['res_t_bound'],num)

        receipe_IC_BC = {}
        idx = 0
        for T in T_IC:
            for P in P_IC:
                # for P_M in P_M_IC:
                    for P_E in P_E_IC:
                        for P_P in P_P_IC:
                            for res_t in res_t_IC:
                                P_M = P - P_E - P_P
                                if P_M >0:
                                    receipe_IC_BC[idx] = {'Temperature': T,
                                                        'Pressure': P,
                                                        'P_Ethane': P_E,
                                                        'P_Propane': P_P,
                                                        'P_Methane': P_M, 
                                                        'res_time': res_t,
                                                        'mass_0': jnp.float32(args['mass_0'])}
                                    idx += 1
        total_batch_num = len(receipe_IC_BC.keys()) 
        print('Total cases:', total_batch_num)
        mini_batch_size = min(100, total_batch_num)
        total_idxs      = jnp.arange(total_batch_num)
        minibatches     = [total_idxs[i:i+mini_batch_size] for i in range(0, total_batch_num, mini_batch_size)]

        mini_receipe_IC_BC = {int(i): receipe_IC_BC[int(idx)] for i,idx in enumerate(minibatches[0])}
        mini_receipe_IC_BC['case_list'] = list(mini_receipe_IC_BC.keys())
        params_tree    = PyTree.set_val(params, val=0)
        Data_IC_BC     = self.get_IC_BC(argsn, Data_exp = mini_receipe_IC_BC)
        D_IC_BC_tree   = PyTree.set_val(Data_IC_BC, val=None)
        Datat_tree     = PyTree.set_val(Data_IC_BC['store_keys'], val=0)
        multi_sintering_vmap = jax.vmap(self.pred_fu, in_axes=(params_tree, D_IC_BC_tree), out_axes=(Datat_tree))

        Datamt = []
        total_bytes = 0

        # for mini_idx in minibatches[:-1]:  # Mini batch
        for mini_idx in tqdm(minibatches[:-1]):
            mini_receipe_IC_BC = {int(i): receipe_IC_BC[int(idx)] for i,idx in enumerate(mini_idx)}
            mini_receipe_IC_BC['case_list'] = list(mini_receipe_IC_BC.keys())
            mini_batch_ICBC = self.get_IC_BC(argsn, Data_exp = mini_receipe_IC_BC)
            batch_Datamt = multi_sintering_vmap(params,mini_batch_ICBC)
            Datamt_save = {'Mass':         jax.device_get(batch_Datamt['Mass'][:,-1,:,0]),
                            'porosity':    jax.device_get(batch_Datamt['porosity'][:,-1,:,:,:]),
                            'P_partial':   jax.device_get(batch_Datamt['P_partial'][:,-1,:,:,0,0]),
                            'P_total':     jax.device_get(batch_Datamt['P_total'][:,-1,:,0,0]),
                            'Temperature': jax.device_get(batch_Datamt['Temperature'][:,-1,:,0,0]),
                            'res_time':    jax.device_get(batch_Datamt['res_time'][:,-1,:,0,0])}
            Datamt.append(Datamt_save)
            for key in Datamt_save.keys():
                mini_batch_byte = 0
                mini_batch_byte += Datamt_save[key].nbytes            
            total_bytes += mini_batch_byte/(1000**3)
            print('Idx:',mini_idx[-1],'\t Total Mem:',total_bytes)
            del Datamt_save, batch_Datamt, mini_receipe_IC_BC, mini_batch_ICBC
            if (mini_idx[-1]+1) % 100000 == 0:
                # Datamt = PyTree.concatenate(Datamt,axis=1)
                PyTree.save(Datamt, path = args['gridsearch_dir'], name="Datamt_GridSearch_idx{:d}".format(mini_idx[-1]+1))
                del Datamt
                Datamt = []
                total_bytes = 0

        mini_receipe_IC_BC = {int(i): receipe_IC_BC[int(idx)] for i,idx in enumerate(minibatches[-1])}
        mini_receipe_IC_BC['case_list'] = list(mini_receipe_IC_BC.keys())
        mini_batch_ICBC = self.get_IC_BC(argsn, Data_exp = mini_receipe_IC_BC)
        D_IC_BC_tree    = PyTree.set_val(mini_batch_ICBC, val=None)
        Datat_tree      = PyTree.set_val(Data_IC_BC['store_keys'], val=0)
        multi_sintering_vmap  = jax.vmap(self.pred_fu, in_axes=(params_tree, D_IC_BC_tree), out_axes=(Datat_tree))
        batch_Datamt    = multi_sintering_vmap(params,mini_batch_ICBC)
        Datamt_save = {'Mass':         jax.device_get(batch_Datamt['Mass'][:,-1,:,0]),
                        'porosity':    jax.device_get(batch_Datamt['porosity'][:,-1,:,:,:]),
                        'P_partial':   jax.device_get(batch_Datamt['P_partial'][:,-1,:,:,0,0]),
                        'P_total':     jax.device_get(batch_Datamt['P_total'][:,-1,:,0,0]),
                        'Temperature': jax.device_get(batch_Datamt['Temperature'][:,-1,:,0,0]),
                        'res_time':    jax.device_get(batch_Datamt['res_time'][:,-1,:,0,0])}

        
        Datamt.append(Datamt_save)
        for key in Datamt_save.keys():
            mini_batch_byte = 0
            mini_batch_byte += Datamt_save[key].nbytes            
        total_bytes += mini_batch_byte/(1024**3)
        print('Idx:',mini_idx[-1],'\t Total Mem:',total_bytes)
        del Datamt_save, batch_Datamt, mini_receipe_IC_BC, mini_batch_ICBC

        PyTree.save(Datamt, path = args['gridsearch_dir'], name="Datamt_GridSearch_idx{:d}".format(minibatches[-1][-1]+1))
        return params



    def save_model(self, args,argsn, params, opt_state, epoch):
        print("Saving model parameters")
        path = args['ckpt_dir']+"/Model_epoch{:d}.hdf5".format(epoch)
        with open(path, 'wb') as file:
            save_pytree = { "params":     params,
                            "opt_state":  opt_state}
            pickle.dump(save_pytree, file)

    def load_model(self, args, epoch):
        print("loading model parameters")
        try:
            path = args['ckpt_dir']+'/Model_epoch{:d}.hdf5'.format(epoch)
            with open(path, 'rb') as file:
                data = pickle.load(file)
            print('Found model at epoch: {:d}'.format(epoch))
        except FileNotFoundError:
            print('Error: Could not find Model')
            return
        
        return  data["params"], data["opt_state"]

