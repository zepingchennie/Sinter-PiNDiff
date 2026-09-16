import jax
import copy, time
import jax.numpy as jnp
import optax
import pickle
import pandas as pd
from functools import partial
from jax import value_and_grad
from sklearn.gaussian_process.kernels import RBF
from sklearn.gaussian_process import GaussianProcessRegressor

from solver.labels import label_data_n_loss
from solver.multi_sintering_solver import MultiSintering_Solver
from utils.utils import PyTree
from utils.post_pred import *
from utils.post import plot_1D
from utils.post_val import plot_valid_molarity, plot_val_Benzinger_Mass
# import matplotlib.pyplot as plt

from utils.jaxinterp2d import interp2d

class Optimizer():

    def __init__(self, train) -> None:
        self.train = train
    
    def add_opt_data(self, args, Datat, name, add_OptCond):
        if args['ExpData_name'] == 'HW_subscale':
            print("Adding next opt cond and Saving synthetic subscale Data")
            Data_exp = self.train.load_data()
            Data_store = {}
            for puck_idx, puck_key in enumerate(self.train.trgt_idx):
                w1, w2 = Data_exp[puck_idx]['Mass_t'][:,2], Data_exp[puck_idx]['Mass_t'][:,3]
                Data_store[puck_idx] = {k: Data_exp[puck_idx][k] for k in Data_exp[puck_idx] if k not in ['Mass_t']}
                
                assert('puck_'+str(puck_idx) == puck_key), 'Puck key dosent match'
                for texp_idx, tsim_idx in enumerate(self.train.trgt_idx[puck_key]):
                    assert(Datat['Mass'][tsim_idx,puck_idx].shape[0] == 1), 'no cut should be given for subscale'
                    Data_store[puck_idx]['mass_'+str(texp_idx)] = w1[texp_idx]*Datat['Mass'][tsim_idx,puck_idx,0] + w2[texp_idx]*Datat['Mass'][tsim_idx+1,puck_idx,0]
            # add optimized condition "add_OptCond"
            Data_store[puck_idx+1] = {k: add_OptCond[k] if k in add_OptCond else Data_store[puck_idx][k] for k in Data_store[puck_idx] }
            Data_store[puck_idx+1]['Run'] = puck_idx+2
            Data_store = [Data_store[k] for k in Data_store]
            df = pd.DataFrame(Data_store)
            df.to_csv(args['in_dir']+'/Exp_data_HW_subscale/'+name+'.csv', index=False)

    def acquisition_fu(self, y_mean2_, std2_, X2_):
        acquisition_fu = y_mean2_+1*std2_
        indices = jnp.where(acquisition_fu == acquisition_fu.max())

        next_OptCond = {'P_Methane':  X2_[0,*indices][0],
                        'Temperature':X2_[1,*indices][0]}
        return next_OptCond

    def fit_GaussianProcessRegressor(self, X1, y1, ng=10):

        X21 = jnp.linspace(400, 1400, ng)
        X22 = jnp.linspace(900, 1100, ng)
        X2  = jnp.stack(jnp.meshgrid(X21, X22, indexing='xy')).reshape(2,ng*ng).T

        kern = RBF(length_scale=1., length_scale_bounds=(100., 500.))
        gpc = GaussianProcessRegressor(kernel=kern, random_state=0).fit(X1, y1)
        y_mean2, y_cov2 = gpc.predict(X2, return_std=False, return_cov=True)
        y2= gpc.sample_y(X2, n_samples=1, random_state=0)
        para= gpc.get_params()
        y_std2 = jnp.sqrt(jnp.diag(y_cov2))
        gpc.kernel_

        X2 = X2.T.reshape(2,ng,ng)
        y_mean2 = y_mean2.reshape(ng,ng)
        y_std2  = y_std2.reshape(ng,ng)
        # y2_ = y2.reshape(ng,ng)
        return y_mean2, y_std2, X2

    def optimize(self, args,argsn, params,):
        
        for opt_i in range(20):
            label_data_n_loss.__init__(self.train, args)
            assert(args['gen_syn_data'] == True), "make gen_syn_data = True, for generating synthetics new sample"
            self.train.gen_syn_data(args,argsn, params, obs_noise=0)

            name="optim_data"
            csv_file = args['in_dir']+"/Exp_data_HW_subscale/"+name+".csv"
            data_frame = pd.read_csv(csv_file)
            data_dict = data_frame.to_dict(orient='records')

            data = jnp.array([[dd_i['P_Methane'], dd_i['Temperature'], dd_i['mass_1']] for dd_i in data_dict])
            X1, y1 = data[:,:2], data[:,3]

            # fig Bayesian regression
            y_mean2, y_std2, X2 = self.fit_GaussianProcessRegressor(X1, y1, ng=10)

            # postprocess
            Data_exp         = self.train.load_data()
            if 'HW_subscale' == args['ExpData_name']:
                Data   = self.train.get_IC_BC(argsn, Data_exp = Data_exp)
            else:
                Data   = self.train.get_IC_BC(argsn)

            if not args['gen_syn_data']:
                params_tree = PyTree.set_val(params, val=0)
                Data_tree   = PyTree.set_val(Data, val=None)
                Data_IC_BC  = self.train.get_IC_BC(argsn)
                Datat_tree  = PyTree.set_val(Data_IC_BC['store_keys'], val=0)
                Datamt = jax.vmap(self.train.multi_sintering_scan, in_axes=(params_tree, Data_tree), out_axes=(Datat_tree))(params, Data)
                Datat = PyTree.extract(Datamt, n=0)
            else:
                Datat = self.train.multi_sintering_scan(params, Data)

            next_OptCond = self.acquisition_fu(y_mean2, y_std2, X2)
            self.add_opt_data(args, Datat, name, add_OptCond = next_OptCond)

            fig, ax = plt.subplots(
                nrows=2, ncols=2, figsize=(6, 6))
            # Plot the distribution of the function (mean, covariance)
            ax[0,0].contourf(X2[0,0,:],X2[1,:,0], y_mean2)
            ax[0,1].contourf(X2[0,0,:],X2[1,:,0], y_std2)
            ax[1,0].scatter(X1[:,0],X1[:,1], c=y1)
            # print(y1)
            ax[1,1].contourf(X2[0,0,:],X2[1,:,0], y_mean2+1*y_std2)
            plt.tight_layout()
            plt.savefig(args['plot_dir']+"/optim.png")


    # def save_model(self, args,argsn, params, opt_state, epoch):
    #     print("Saving model parameters")
    #     path = args['ckpt_dir']+"/Model_epoch{:d}.hdf5".format(epoch)
    #     with open(path, 'wb') as file:
    #         save_pytree = { "params":     params,
    #                         "opt_state":  opt_state}
    #         pickle.dump(save_pytree, file)

    # def load_model(self, args, epoch):
    #     print("loading model parameters")
    #     try:
    #         path = args['ckpt_dir']+'/Model_epoch{:d}.hdf5'.format(epoch)
    #         with open(path, 'rb') as file:
    #             data = pickle.load(file)
    #         print('Found model at epoch: {:d}'.format(epoch))
    #     except FileNotFoundError:
    #         print('Error: Could not find Model')
    #         return
        
    #     return  data["params"], data["opt_state"]



# class Optimizer_HW_subscale():
def optimize(args,inputs,datamt,sigma=1,keep_top=10,sigma_decay=0.1):
    '''
    n: Number of times optimized
    sigma: Controls the spread of new samples around best ones.
    '''
    y = jnp.mean(datamt['Mass'][:,-1,:,0],axis=0)
    # for opt_i in range(n):
    # y_top_idx = jnp.argsort(y)[-keep_top:]
    # y_top_idx = list(jnp.argsort(y)[-keep_top:])
    y_top_idx = list(map(int, jnp.argsort(y)[-keep_top:].tolist()))
    # inputs_top = inputs[y_top_idx]
    conditions = inputs[0].keys()
    # mu = inputs_top
    sigma *= sigma_decay
    updated_inputs = {}


    # Can we vmap this??? -----------------------------------------------------------------------------------------
    idx = 0 
    for case in y_top_idx:
        for case_i in y_top_idx:
            updated_inputs[idx] = {}
            for condition in conditions:
                updated_inputs[idx][condition] = inputs[case_i][condition]*sigma + inputs[case][condition]
            updated_inputs[idx]['Temperature'] = jnp.clip(updated_inputs[idx]['Temperature'],a_min=args['T_bound'][0],    a_max=args['T_bound'][1])
            updated_inputs[idx]['Pressure']    = jnp.clip(updated_inputs[idx]['Pressure'],   a_min=args['P_bound'][0],    a_max=args['P_bound'][1])
            updated_inputs[idx]['P_Ethane']    = jnp.clip(updated_inputs[idx]['P_Ethane'],   a_min=args['P_M_bound'][0],  a_max=args['P_M_bound'][1])
            updated_inputs[idx]['P_Propane']   = jnp.clip(updated_inputs[idx]['P_Propane'],  a_min=args['P_E_bound'][0],  a_max=args['P_E_bound'][1])
            updated_inputs[idx]['P_Methane']   = jnp.clip(updated_inputs[idx]['P_Methane'],  a_min=args['P_P_bound'][0],  a_max=args['P_P_bound'][1])
            updated_inputs[idx]['res_time']    = jnp.clip(updated_inputs[idx]['res_time'],   a_min=args['res_t_bound'][0],a_max=args['res_t_bound'][1])
            idx += 1
    
    updated_inputs['case_list'] = list(updated_inputs.keys())

    # for mu_i in mu:
    #     updated_inputs.append(inputs*sigma + mu_i)

    # updated_inputs = jnp.concatenate(updated_inputs)
    # updated_inputs = jnp.clip(updated_inputs,a_min=-2,a_max=2)
    return updated_inputs