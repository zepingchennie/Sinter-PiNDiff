import jax
import copy, time
import gc
import jax.numpy as jnp
import numpy as np
import optax
import pickle
from functools import partial
from jax import value_and_grad
from jax import make_jaxpr
from solver.sintering_solver import Sintering_Solver
from solver.multi_sintering_solver import MultiSintering_Solver
from solver.labels import label_data_n_loss
from solver.optimizer import optimize
from utils.utils import PyTree
from utils.post_pred import *
from utils.post import plot_1D, plot_1D_T
from utils.post_val import plot_valid_molarity, plot_val_Benzinger_Mass

from utils.jaxinterp2d import interp2d

class Trainer(MultiSintering_Solver,
              label_data_n_loss):

    def __init__(self, args,models,opt_fu) -> None:
        MultiSintering_Solver.__init__(self, args,models)
        label_data_n_loss.__init__(self, args)

        self.models_key = jax.tree_util.tree_map(lambda x: 0, models)
        i, self.var_list = 0, {}
        if args['learn_Para']:
            i, self.var_list[i] = i+1, {'Phy':0,'value':0}
            i, self.var_list[i] = i+1, {'Phy':0,'order':0}
        if args['learn_Nk_g'] or args['learn_ND_rho'] or args['learn_N_SIF']:
            i, self.var_list[i] = i+1, {'NN':0,'value':0}
            i, self.var_list[i] = i+1, {'NN':0,'order':0}
        i, self.var_list[i] = i+1, {'UQ':0,'value':0}

        self.Par_update_para = jax.tree_util.Partial(self.update_para_fu, opt_fu=opt_fu)

        
        # num_cases = self.num_case
        # if args['train_model'] is False:
        #     num_cases = 4
            
        # else:
        #     num_cases = 1
        num_cases = 3
        if 'ND' in args['ExpData_name']:
            self.plot_pred = jax.tree_util.Partial(plot_pred_ExpObs_ND, num_cases=num_cases)
        elif 'Laha' in args['ExpData_name']:
            self.plot_pred = jax.tree_util.Partial(plot_pred_ExpObs_Laha, num_cases=num_cases)
        elif 'Han' in args['ExpData_name']:
            self.plot_pred = jax.tree_util.Partial(plot_pred_ExpObs_Laha, num_cases=num_cases)
        elif 'Gupta' in args['ExpData_name']:
            self.plot_pred = jax.tree_util.Partial(plot_pred_ExpObs_Laha, num_cases=num_cases)
            # self.plot_pred = jax.tree_util.Partial(plot_pred_ExpObs_Gupta, num_cases=num_cases)

    def update_para_fu(self,params,grads, opt_state,opt_fu, var):
        var = list(var.keys())
        update, opt_state[var[0]][var[1]] = opt_fu[var[0]][var[1]](grads[var[0]][var[1]], opt_state[var[0]][var[1]])
        params[var[0]][var[1]] = optax.apply_updates(params[var[0]][var[1]], update)
        return params, opt_state


    @partial(jax.jit, static_argnums=(0,))
    def loss_fu(self,params,argsn, Data_IC_BC,Data_Exp):
        Datat = self.multi_sintering_scan(params, Data_IC_BC)
        err   = self.err_with_observables(params, Datat,Data_Exp)
        err['L2_reg'] = 0
        for key in list(self.models_key.keys()):
            for w in jax.tree_util.tree_leaves(params['NN']['value'][key]):
                err['L2_reg'] += 1e-7*jnp.mean(jnp.square(w))
                
        err['E_sol_err'] = 1e-2*jnp.mean(jnp.sqrt(Datat['Error']))
        return err['err_total']+err['L2_reg'], (Datat,err)

    @partial(jax.jit, static_argnums=(0,))
    def update_fu(self,params,opt_state,Data_IC_BC, Data_exp,mask_ud,argsn):
        value, grads = value_and_grad(self.loss_fu, has_aux=True)(params,argsn, Data_IC_BC,Data_exp)
        loss, (Datat,err)  = value 

        grads['Phy'] = jax.tree_util.tree_map(lambda g, m: g*m, grads['Phy'], mask_ud)
        grads['UQ']  = jax.tree_util.tree_map(lambda g: jnp.clip(g, min=-.1, max=.1), grads['UQ'])

        for var in self.var_list:
            params, opt_state = self.Par_update_para(params,grads, opt_state, var=self.var_list[var])

        return params, opt_state, loss, Datat, err
    
    def extract_ICBC(self,Data_IC_BC, idxs):
        mini_batch_ICBC = {}
        for key in Data_IC_BC.keys():
            if key in ['porosity_IC','porosity','density','porosity_pre','Temperature']:
                mini_batch_ICBC[key] = Data_IC_BC[key][idxs]
            else:
                mini_batch_ICBC[key] = Data_IC_BC[key]
            # mini_batch_ICBC['OptCond'] = {self.idx2case[idx]:Data_IC_BC['OptCond'][self.idx2case[idx]] for idx in idxs}
        return mini_batch_ICBC
    
    def extract_exp(self,Data_exp, idxs):
        mini_batch_exp = {}
        for i, idx in enumerate(idxs):
            key = Data_exp['case_list'][idx]
            mini_batch_exp[i] = Data_exp[key]
            mini_batch_exp[i]['case_idx'] = idx
        return mini_batch_exp


    def train(self, args,argsn, params,opt_state,mask_ud):
        Data_exp         = self.load_data()
        if args['ExpData_name'] == 'None' :
            Data_IC_BC   = self.get_IC_BC(argsn)
        else:
            Data_IC_BC   = self.get_IC_BC(argsn, Data_exp = Data_exp)
            
        idxs       = jnp.arange(len(Data_exp['case_list']))
        mini_batch_ICBC  = self.extract_ICBC(Data_IC_BC, idxs)
        mini_batch_exp   = self.extract_exp(Data_exp, idxs)
            
        self.update      = jax.tree_util.Partial(self.update_fu, mask_ud=mask_ud,argsn=argsn)
        Datat_tree       = PyTree.set_val(Data_IC_BC['store_keys'], val=0)
        err_tree         = {'E_sol_err':0,'L2_reg':0,'err_total':0, 'err_grain':0,'err_rho':0}
        D_IC_BC_tree     = PyTree.set_val(mini_batch_ICBC, val=None)
        D_exp_tree       = PyTree.set_val(mini_batch_exp, val=None)
        params_tree      = PyTree.set_val(params, val=0)
        opt_state_tree   = PyTree.set_val(opt_state, val=0)
        self.update_vmap = jax.vmap(self.update, in_axes=(params_tree,opt_state_tree, D_IC_BC_tree, D_exp_tree), out_axes=(params_tree,opt_state_tree,0,Datat_tree,err_tree))

        TrainLossStore, PhyParaStore = [], []
        print('Training Model')
        for epoch in range(argsn['epochstart']+1, argsn['nepoch']+1):
            loss = 0
            err = err_tree.copy()
            mini_batch_ICBC = self.extract_ICBC(Data_IC_BC, idxs)
            mini_batch_exp  = self.extract_exp(Data_exp, idxs)
            params, opt_state, batch_loss, batch_Datamt, batch_err  = self.update_vmap(params,opt_state,mini_batch_ICBC,mini_batch_exp)
            loss += batch_loss
            err  = {key: err[key] +  batch_err[key] for key in batch_err.keys()}
            Datamt = {k:batch_Datamt[k] for k in ['D0_param','Q_rho_param','k0_param','Q_G_param','D_rho','k_g','Mass','C0','Temperature','density','gbl_porosity', 'gbl_density','grain','porosity','Error','time','J','SIF','ramp_rate','x_dopant','x_base']}
                
            sort_idx = loss.argsort()
            # Print Error
            print(
                f"{epoch} | "
                f"{loss[sort_idx[0]]:.3e} {loss[sort_idx[-1]]:.3e} | "
                f"rho: {err['err_rho'][sort_idx[-1]]:.3e} "
                f"grain: {err['err_grain'][sort_idx[-1]]:.3e} | "
                f"{jnp.mean(Datamt['density'][:,-1,-1]):.3e} "
                f"{jnp.mean(Datamt['grain'][:,-1,-1]):.3e}"
            )
            TrainLossStore.append(loss)
            
            if jnp.max(Datamt['Error']) > 1e-1: 
                raise ValueError('Error = '+str(jnp.max(Datamt['Error']))+' Increase Gauss-Siedel iteration')

            if epoch%args['save_model_depoch'] == 0 or epoch == argsn['nepoch']-1: 
                self.save_model(args,argsn, params, opt_state, epoch)
                save_dict = {**Datamt, **Data_IC_BC['OptCond']}
                PyTree.save(save_dict, path = args['ckpt_dir'], name="Datamt_epoch{:d}".format(epoch))
                TrainLossStack = PyTree.stack(TrainLossStore)
                PyTree.save(TrainLossStack, path = args['ckpt_dir'], name="TrainLoss")
                del save_dict, TrainLossStack
            
            if epoch%args['plot_train_depoch'] == 0:
                self.plot_pred(epoch=epoch, args=args, params=params, Datamt=Datamt, Data_exp=Data_exp, replace=True)
                Datat = PyTree.extract(Datamt, n=0)
                Datat['grid_x']=Data_IC_BC['grid_r']
                Datat['grid_z']=Data_IC_BC['grid_z']
                # plot_1D_T(args,Datat, tsteps=6, case=0)
                       

        
        # Train_loss_file.close()
        self.save_model(args,argsn, params, opt_state, epoch)

        # Datamt         = PyTree.stack(Datamt)
        TrainLossStore = PyTree.stack(TrainLossStore)
        # PyTree.save({**Datamt, **Data_IC_BC['OptCond']}, path = args['ckpt_dir'], name="Datamt_epoch{:d}".format(epoch))
        PyTree.save(Datamt, path = args['ckpt_dir'], name="Datamt_epoch{:d}".format(epoch))
        PyTree.save(TrainLossStore, path = args['ckpt_dir'], name="TrainLoss")
        sort_idx = loss.argsort()
        # plot_loss(args, n=[sort_idx[0],sort_idx[args['no_of_models']//2],sort_idx[-1]])
        # Datat = PyTree.extract(Datat, n=0)
        self.plot_pred(epoch=epoch, args=args, params=params, Datamt=Datamt, Data_exp=Data_exp, replace=True)
        # plot_Mass(epoch, args, Datat, Data_exp, P_cases=args['P_partial'], name='train', replace=True)

        return params
    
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

    def test(self, args,argsn, params):
        print('Testing Model')
        Data_exp = self.load_data() 
        if args['ExpData_name']:
            Data_IC_BC   = self.get_IC_BC(argsn, Data_exp = Data_exp)
        else:
            Data_IC_BC = self.get_IC_BC(argsn)

        idxs = jnp.arange(len(Data_exp['case_list']))
        mini_batch_ICBC     = self.extract_ICBC(Data_IC_BC, idxs)
        mini_batch_exp      = self.extract_exp(Data_exp, idxs)
        D_IC_BC_tree        = PyTree.set_val(mini_batch_ICBC, val=None)
        D_exp_tree          = PyTree.set_val(mini_batch_exp, val=None)
        Datat_tree          = PyTree.set_val(Data_IC_BC['store_keys'], val=0)
        err_tree            = {'E_sol_err':0,'L2_reg':0,'err_total':0, 'err_grain':0,'err_rho':0}
        params_tree         = PyTree.set_val(params, val=0)
        loss_vmap           = jax.vmap(self.loss_fu, in_axes=(params_tree, None, D_IC_BC_tree, D_exp_tree), out_axes=(0, (Datat_tree,err_tree)))
        loss, (Datamt, err) = loss_vmap(params,argsn, mini_batch_ICBC, mini_batch_exp)        
        print(loss)
        
        if jnp.max(Datamt['Error']) > 1e-1: 
            raise ValueError('Error = '+str(jnp.max(Datamt['Error']))+'Increase Gauss-Siedel iteration')
        
        PyTree.save(Datamt, path = args['ckpt_dir'], name="Datamt_test_epoch{:d}".format(argsn['epochstart']))
        
        self.plot_pred(epoch=argsn['epochstart'], args=args, params=params, Datamt=Datamt, Data_exp=Data_exp, replace=True)
        

        return params
    



    def gen_syn_data(self, args,argsn, params, obs_noise=1e-1):

        name="traning_data" if args['train_model'] else "testing_data"

        print('Generating synthetic for '+ name)

        if 'HW_subscale' == args['ExpData_name']:
            Data_exp     = self.load_data()
            Data_IC_BC   = self.get_IC_BC(argsn, Data_exp = Data_exp)
        else:
            Data_IC_BC   = self.get_IC_BC(argsn)
            
        # Datat = self.sintering_solver(params, Data_IC_BC)
        Datat = self.multi_sintering_solver(params, Data_IC_BC)
        Datat['Mass_obs'] = Datat['Mass'] + obs_noise*jax.random.normal(jax.random.PRNGKey(int(time.time())), shape=Datat['Mass'].shape)
        self.save_data(args, Datat, name=name)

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