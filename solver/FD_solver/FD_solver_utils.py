import jax
import jax.numpy as jnp
from functools import partial

from utils.utils import get_params

class Diffusion_rho_Coeff:
    def __init__(self, args, models) -> None:
        self.D_rho_coeff = args['Deff_coeff']
        self.D_rho_order = args['Deff_order']
        if args['learn_ND_rho']:
            self.get_D_rho = jax.tree_util.Partial(models['D_rho'].apply)
            # self.get_D_rho = jax.tree_util.Partial(self.Deff_NN)
            # self.D_rho_NN = jax.tree_util.Partial(models['D_rho'].apply)
        else:
            self.get_D_rho = jax.tree_util.Partial(self.Deff_rho_fu_ana)

    @staticmethod
    def _arr(x):
        return x if isinstance(x, jnp.ndarray) else jnp.asarray(x)

    def Deff_rho_fu_ana(self, params, Data):
        Deff = self.D_rho_coeff*10**self.D_rho_order *jnp.exp(-Data['Q']/(Data['Ru']*Data['Temperature']))
        return Deff
    
    @partial(jax.jit, static_argnums=(0,))
    def Deff_NN(self, params,Data):
        Deff = self.D_rho_coeff*10**self.D_rho_order *jnp.exp(-Data['Q']/(Data['Ru']*Data['Temperature']))
        # NN  = self.D_rho_NN(params,Data, Deff)
        # return Deff + 0.01*NN
        return self.D_rho_NN(params,Data) #+ 0.01*NN
    
class Diffusion_g_Coeff:
    def __init__(self, args, models) -> None:
        self.k_g_coeff = args['k0']
        if args['learn_Nk_g']:
            self.get_k_g = jax.tree_util.Partial(models['k_g'].apply)
        else:
            self.get_k_g = jax.tree_util.Partial(self.k_g_fu_ana)

    @staticmethod
    def _arr(x):
        return x if isinstance(x, jnp.ndarray) else jnp.asarray(x)

    def k_g_fu_ana(self, params, Data):
        Deff = self.k_g_coeff * jnp.exp(-Data['Q_G']/(Data['Ru']*Data['Temperature']))
        return Deff    


class C0_solver():
    def __init__(self, args, models) -> None:
        self.C0_coeff = args['C0_coeff']
        self.get_C0 = jax.tree_util.Partial(self.C0_coble)

    @partial(jax.jit, static_argnums=(0,))
    def C0_coble(self, params,Data):
        # Grain-boundary diffusion
        V_m = Data['M_ThO2'] / Data['rho_ThO2']
        atomic_vol = V_m / Data['N_A']
        C0 = self.C0_coeff*atomic_vol
        # return V_m,0
        return C0,0
    
class SIF_solver():
    def __init__(self, args, models) -> None:
        if args['learn_N_SIF']:
            self.get_SIF = jax.tree_util.Partial(self.SIF_NN)
            self.SIF_corrNN = jax.tree_util.Partial(models['SIF'].apply)
        else:
            self.get_SIF = jax.tree_util.Partial(self.SIF_ana)

    @partial(jax.jit, static_argnums=(0,))
    def SIF_ana(self, params,Data):
        # Coble-type form (for 0.6 < ρ < 0.95):
        rel_rho = Data['density']/Data['rho_ThO2']
        SIF = jnp.power(1-rel_rho,(1/2))
        # SIF = rel_rho*(1-rel_rho)**0.5
        # SIF = Data['density']*0+1.
        return SIF
    
    @partial(jax.jit, static_argnums=(0,))
    def SIF_NN(self, params,Data):
        SIF = jnp.power(1-Data['density']/Data['rho_ThO2'],(-1/2))
        NN  = self.SIF_corrNN(params,Data, SIF)
        # return SIF + NN
        return SIF*(1 + 0.01*NN)