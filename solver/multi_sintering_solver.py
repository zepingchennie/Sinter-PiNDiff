import numpy as np
import pickle, copy
import pandas as pd 
import jax
import jax.numpy as jnp
from solver.sintering_solver import Sintering_Solver

from utils.jaxinterp2d import interp2d

class MultiSintering_Solver():

    def __init__(self, args,models) -> None:
        
        if args['grid_type'] =='Cylindrical2D':
            assert(len(args['lx']) == len(args['lz'])), "the number of geom in lx and lz should be same" 
        assert(len(args['nSec']) <= len(args['lx'])), "the len of nSec <= args['lx'] and args['lz']" 
        self.nSintering = len(args['nSec'])
        self.Sintering = []
        for iSintering in range(self.nSintering):
            self.Sintering.append(Sintering_Solver(args,models,iSintering))
        
        self.interp2D_vmap = jax.vmap(interp2d, in_axes=(None,None,None,None, 0), out_axes=(0))                     

    def get_MultiSintering_grid(self):
        return [self.Sintering[iSintering].Grid_var for iSintering in range(self.nSintering)]

    def get_IC_BC(self, argsn, Data_exp = None):
        # synthetic
        if not Data_exp:
            T  = argsn['Temperature']
            Pt = argsn['P_total']
            Px = argsn['P_partial']
            # Data = {**argsn, **self.Sintering[0].Grid}
            Data = {**argsn}
            Data.update(self.Sintering[0].Grid_var)
            Data.update(self.Sintering[0].Sintering_var)

            Data['batch'] = len(T)*len(Pt)*len(Px)
            
            OptCond = {'T':[], 'Pt':[], 'Px':[]}
            Temperature1, P_total1, P_partial1 = [], [], []
            for i, Ti in enumerate(T):
                for j, Pj in enumerate(Pt):
                    for k, Pk in enumerate(Px):
                        OptCond['T'].append(Ti) 
                        OptCond['Pt'].append(Pj) 
                        OptCond['Px'].append(Pk) 
                        Temperature1.append(T[i]*jnp.ones(Data['grid_shape']))
                        P_total1.append(Pt[j]*jnp.ones(Data['grid_shape']))
                        P_partial1.append(Px[k]*jnp.ones([1,*Data['grid_shape']]))
            Data['density'] = jnp.ones([Data['batch'], *Data['grid_shape']])*Data['density_IC']
        else:
            Data = {**argsn}
            Data.update(self.Sintering[0].Grid_var)
            Data.update(self.Sintering[0].Sintering_var)

            Data['batch'] = len(Data_exp['case_list'])
        
            OptCond = {} 
            idx2case = []
            Temperature1 = []
            T_hold1 = []
            ramp_rate1 = []
            time_hold1 = []
            x_dopant = []
            x_base = []
            Data['D_rho']       = jnp.ones([Data['batch'], *Data['grid_shape']])
            Data['grain']       = jnp.ones([Data['batch'], *Data['grid_shape']]) * Data['grain0']
            Data['C0']          = jnp.ones([Data['batch'], *Data['grid_shape']])
            Data['density']     = jnp.ones([Data['batch'], *Data['grid_shape']])
            Data['porosity_IC'] = jnp.ones([Data['batch'], *Data['grid_shape']])

            vol = (jnp.pi*(argsn['lx'][0][1]**2-argsn['lx'][0][0]**2)*(argsn['lz'][0][1]-argsn['lz'][0][0]))
            for i,case in enumerate(Data_exp['case_list']):   
                # Temperature1.append(298.*jnp.ones(Data['grid_shape']))
                ramp_rate1.append(Data_exp[case]['ramp_rate']*jnp.ones(Data['grid_shape']))
                if Data_exp[case]['ramp_rate'] == 0:
                    Temperature1.append(Data_exp[case]['Temperature']*jnp.ones(Data['grid_shape'])+273)
                    T_hold1.append(Data_exp[case]['Temperature']*jnp.ones(Data['grid_shape'])+273)
                    x_dopant.append(Data_exp[case]['x_dopant']*jnp.ones(Data['grid_shape']))
                    x_base.append(Data_exp[case]['x_base']*jnp.ones(Data['grid_shape']))
                # ND
                else:
                    Temperature1.append((Data_exp[case]['Temperature']*0+298)*jnp.ones(Data['grid_shape']))
                    T_hold1.append((Data_exp[case]['Temperature'])*jnp.ones(Data['grid_shape']))
                    # time_hold1.append(Data_exp[case]['time_hold']*jnp.ones(Data['grid_shape']))

                Data['density']     = Data['density'].at[i].set(Data_exp[case]['rho_t'][0,1])
                Data['porosity_IC'] = Data['porosity_IC'].at[i].set(Data['porosity_IC'][i] * (1 - (Data['density'][i] )))
                OptCond[case] = {}
                OptCond[case]['T']   = Data_exp[case]['Temperature']
                OptCond[case]['idx'] = i
                idx2case.append(case)

        Data['OptCond']     = OptCond
        # Data['time_hold'] = jnp.array(time_hold1)
        Data['Temperature'] = jnp.array(Temperature1)
        Data['ramp_rate']   = jnp.array(ramp_rate1)
        Data['T_hold']      = jnp.array(T_hold1)
        Data['porosity']    = jnp.copy(Data['porosity_IC'])
        Data['x_dopant']    = jnp.array(x_dopant)
        Data['x_base']      = jnp.array(x_base)
   
   
        # ====== STATE you add once at t=0 ======
        Data['J'] = jnp.ones((Data['batch'], *Data['grid_shape']))  # χ ∈ {0,1}

        # --- Compute axisymmetric control volumes exactly ---
        r_nodes = Data['grid_r'][:, 0]      # (nx,)
        z_nodes = Data['grid_z'][0, :]      # (nz,)

        # radial and axial edges
        r_edges = jnp.concatenate([
            r_nodes[:1]*0,                           # inner edge at 0
            0.5 * (r_nodes[1:] + r_nodes[:-1]),     # midpoints
            r_nodes[-1:]                             # outer boundary
        ])
        z_edges = jnp.concatenate([
            z_nodes[:1]*0,
            0.5 * (z_nodes[1:] + z_nodes[:-1]),
            z_nodes[-1:]
        ])
        # exact annular area and dz widths
        area_shell = jnp.pi * (r_edges[1:]**2 - r_edges[:-1]**2)   # (nx,)
        dz_width   = (z_edges[1:] - z_edges[:-1])                  # (nz,)
        # final cell volumes (axisymmetric)
        Data['cell_dV'] = area_shell[:, None] * dz_width[None, :]
        return Data


    def multi_sintering_scan(self, params,Data_IC_BC):
        
        Datat = self.Sintering[0].sintering_solver_scan(params,Data_IC_BC)
        for iSintering in range(1,self.nSintering):
            # Data_IC_BC = self.update_IC_BC(Data_IC_BC, Datat, iSintering)
            Datat_next = self.Sintering[iSintering].sintering_solver_scan(params,Data_IC_BC)
            for key in list(Data_IC_BC['store_keys'].keys()):
                Datat[key] = jnp.concatenate((Datat[key],Datat_next[key]))
        return Datat
    
    def multi_sintering_solver_debug(self, params,Data_IC_BC):
        Datat = self.Sintering[0].sintering_solver_debug(params,Data_IC_BC)
        for iSintering in range(1,self.nSintering):
            # Data_IC_BC = self.update_IC_BC(Data_IC_BC, Datat, iSintering)
            Datat_next = self.Sintering[iSintering].sintering_solver_debug(params,Data_IC_BC)
            for key in list(Data_IC_BC['store_keys'].keys()):
                Datat[key] = jnp.concatenate((Datat[key],Datat_next[key]))
        
        return Datat

    def save_data(self, args, Datat, name="traning_data"):
        if args['ExpData_name'] == 'HW_subscale':
            print("Saving synthetic subscale Data")
            Data_exp = self.load_data()
            Data_store = {}
            for puck_idx, puck_key in enumerate(self.trgt_idx):
                w1, w2 = Data_exp[puck_idx]['Mass_t'][:,2], Data_exp[puck_idx]['Mass_t'][:,3]
                Data_store[puck_idx] = {k: Data_exp[puck_idx][k] for k in Data_exp[puck_idx] if k not in ['Mass_t']}
                # del Data_exp[puck_idx]['Mass_t']
                assert('puck_'+str(puck_idx) == puck_key), 'Puck key dosent match'
                for texp_idx, tsim_idx in enumerate(self.trgt_idx[puck_key]):
                    assert(Datat['Mass'][tsim_idx,puck_idx].shape[0] == 1), 'no cut should be given for subscale'
                    Data_store[puck_idx]['mass_'+str(texp_idx)] = w1[texp_idx]*Datat['Mass'][tsim_idx,puck_idx,0] + w2[texp_idx]*Datat['Mass'][tsim_idx+1,puck_idx,0]
            Data_store = [Data_store[k] for k in Data_store]
            df = pd.DataFrame(Data_store)
            df.to_csv(args['in_dir']+'/Exp_data_HW_subscale/'+name+'.csv', index=False)

        else:
            print("Saving synthetic Data")
            path = args['out_dir']+"/"+name+".hdf5"
            with open(path, 'wb') as file:
                save_pytree = Datat
                pickle.dump(save_pytree, file)
   
