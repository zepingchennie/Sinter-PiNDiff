import jax
import jax.numpy as jnp
import numpy as np
from functools import partial

from solver.grid_bc import grid
from solver.FD_solver.density_solver import Density_Solver
from solver.FD_solver.grain_solver import Grain_Solver
from solver.FD_solver.porosity_solver import Porosity_Solver
from solver.FD_solver.FD_solver_utils import Diffusion_rho_Coeff,Reaction_g_Coeff,C0_solver,SIF_solver
# from solver.labels import label_data_n_loss
from utils.utils import get_Mass, get_gbl_porosity, get_params



class Sintering_Solver(grid,
                Density_Solver,
                Grain_Solver,
                Porosity_Solver,
                Diffusion_rho_Coeff,
                Reaction_g_Coeff,
                SIF_solver,
                C0_solver):

    def __init__(self, args,models,iSintering) -> None:
        grid.__init__(self, args,iSintering)
        Density_Solver.__init__(self)
        Grain_Solver.__init__(self)
        Diffusion_rho_Coeff.__init__(self, args,models)
        Reaction_g_Coeff.__init__(self, args,models)
        C0_solver.__init__(self, args,models)
        SIF_solver.__init__(self, args,models)
        
        assert(args['sample_cutx'][-1] == args['nx']), 'sample_cutx != nx'
        assert(args['sample_cutz'][-1] == args['nz']), 'sample_cutz != nz'

        self.iSintering = iSintering
        self.get_Mass = jax.tree_util.Partial(get_Mass, scx=args['sample_cutx'],scz=args['sample_cutz'])

        self.Sintering_var = {}
        ntimes = int(args['nSec'][iSintering]/args['dt'])
        self.Sintering_var['time'] = jnp.arange(ntimes+1)*args['dt'] + sum([0, *args['nSec']][:iSintering+1])
        self.Sintering_var['store_keys']  = { 'C0':0,'grain':0, 'porosity':0, 'density':0, 'D_rho':0, 'k_g':0,
                                        'D0_param':0, 'Q_rho_param':0, 'k0_param':0, 'Q_G_param':0,
                                        'gbl_porosity':0, 'gbl_density':0, 'Mass':0, 'Error':0, 'time':0,
                                        'Temperature':0, 'J':0, 'SIF':0,'ramp_rate':0,'x_dopant':0,'x_base':0} 
 
        self.mol_iter    = args['mol_iter']
        self.mol_iter_IC = args['mol_iter_IC']
        print("no of iteration = ", self.mol_iter, self.mol_iter_IC )
    
    def step_time(self, params, Data):

        Data['C0'], Error = self.get_C0(params,Data)
        Data['D_rho']     = self.get_D_rho(params,Data)
        Data['k_g']       = self.get_k_g(params,Data)
        Data['SIF']       = self.get_SIF(params,Data)

        Data['density']   = self.stepintime_density(params,Data)
        Data['grain']     = self.stepintime_grain(params,Data)
        
        Data['Temperature'] = Data['dt'] * Data['ramp_rate'] + Data['Temperature']
        Data['Temperature'] = jnp.minimum(Data['Temperature'], Data['T_hold'])

        # === shrink the *volume weights* using J ===
        Data['J'] = (1.0 - Data['porosity_IC']) / (1.0 - Data['porosity'])          # local volume ratio

        return Data, Error

    def sintering_solver_scan(self, params,Data):
        
        @jax.checkpoint
        @jax.jit
        def step_time_loop(carry, _, params):
            Data, Error = carry
            gbl_porosity = get_gbl_porosity(Data)
            rho_b       = Data['density']                    # per-cell bulk density, already zeroed in air
            gbl_density = jnp.mean(Data['density'],axis=(1,2))
            
            dV          = Data['cell_dV'] * Data['J']        # axisymmetric cell volumes (include 2πr)
            mass        = jnp.sum(rho_b * dV, axis=(1,2))    # (batch,time) shape as in your arrays
    
            store = {'gbl_porosity':gbl_porosity,
                     'gbl_density': gbl_density,
                     'Mass':mass[jnp.newaxis],
                     'Error':Error,
                     'D0_param':get_params(params,'D_rho'),
                     'Q_rho_param':get_params(params,'Q_rho'),
                     'k0_param':get_params(params,'k0'),
                     'Q_G_param':get_params(params,'Q_G')}   
            
            for key in list(self.Sintering_var['store_keys'].keys()):
                if key not in store.keys():
                    store[key] = Data[key]
            
            Data, Error = self.step_time(params,Data)
    
            carry = Data, Error  
            return carry, store
    
    
        Data['C0'], Error = self.get_C0(params,Data)
        Data['D_rho']     = self.get_D_rho(params,Data)
        Data['k_g']       = self.get_k_g(params,Data)
        Data['SIF']       = self.get_SIF(params,Data)
        # Data['density']  = self.stepintime_density(params,Data)
        # Data['grain']    = self.stepintime_grain(params,Data)
        # Data['porosity'] = self.stepintime_porosity(params,Data)
        step_time_loopfu = partial(step_time_loop, params=params)
        _, Datat         = jax.lax.scan(step_time_loopfu, init=(Data, Error), xs=None, length=len(Data['time']))
        
        Datat['time'] = Data['time']  
        return Datat