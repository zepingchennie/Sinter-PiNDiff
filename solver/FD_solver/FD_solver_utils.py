import jax
import jax.numpy as jnp
from functools import partial

from utils.utils import get_params

class Diffusion_rho_Coeff:
    def __init__(self, args, models) -> None:
        self.D0_coeff = args['D0_coeff']*10**args['D0_order']
        self.Q_rho    = args['Q_rho_coeff']*10**args['Q_rho_order']
        if args['learn_ND_rho']:
            # self.get_D_rho = jax.tree_util.Partial(models['D_rho'].apply)

            self.get_D_rho = jax.tree_util.Partial(self.D_rho_fu_NN)
            self.D_rho_NN = jax.tree_util.Partial(models['D_rho'].apply)
        elif args['learn_Para']:
            self.get_D_rho = jax.tree_util.Partial(self.Deff_rho_fu_para)
        else:
            self.get_D_rho = jax.tree_util.Partial(self.Deff_rho_fu_ana)

    @staticmethod
    def _arr(x):
        return x if isinstance(x, jnp.ndarray) else jnp.asarray(x)

    def Deff_rho_fu_ana(self, params, Data):
        Deff = self.D0_coeff*jnp.exp(-self.Q_rho/(Data['Ru']*Data['Temperature']))
        return Deff
    
    def Deff_rho_fu_para(self, params, Data):
        D_opt = get_params(params, 'D_rho')
        Q_opt = get_params(params, 'Q_rho')
        Deff  = D_opt * jnp.exp(-Q_opt/(Data['Ru']*Data['Temperature']))
        return Deff

    @partial(jax.jit, static_argnums=(0,))
    def D_rho_fu_NN(self, params,Data):
        D_rho = self.Deff_rho_fu_ana(params, Data)
        NN  = self.D_rho_NN(params,Data, D_rho)
        return NN
    
class Reaction_g_Coeff:
    def __init__(self, args, models) -> None:
        self.k_coeff = args['k_coeff'] *10**args['k_order']
        self.Q_g     = args['Q_G_coeff'] *10**args['Q_G_order']

        if args['learn_Nk_g']:
            # self.get_k_g = jax.tree_util.Partial(models['k_g'].apply)

            self.get_k_g = jax.tree_util.Partial(self.k_g_fu_NN)
            self.k_g_NN = jax.tree_util.Partial(models['k_g'].apply)
        elif args['learn_Para']:
            self.get_k_g = jax.tree_util.Partial(self.k_g_fu_para)
        else:
            self.get_k_g = jax.tree_util.Partial(self.k_g_fu_ana)

    @staticmethod
    def _arr(x):
        return x if isinstance(x, jnp.ndarray) else jnp.asarray(x)

    def k_g_fu_ana(self, params, Data):
        # Activation energy and a pore pinning effect (Zener pinning)
        # Pores pin grain boundaries: G_dot is suppressed when porosity is high.
        rho = jnp.clip(Data['density'], 0.01, 0.999)
        pinning_factor = jnp.power(rho, 3.0) # Suppresses growth at low density
        k_G = self.k_coeff * jnp.exp(-self.Q_g/(Data['Ru']*Data['Temperature'])) * pinning_factor
        return k_G    

    def k_g_fu_para(self, params, Data):
        k0_opt = get_params(params, 'k0')
        Qg_opt = get_params(params, 'Q_G')
        rho = jnp.clip(Data['density'], 0.01, 0.999)
        pinning_factor = jnp.power(rho, 3.0) # Suppresses growth at low density
        k_G = k0_opt * jnp.exp(-Qg_opt/(Data['Ru']*Data['Temperature'])) * pinning_factor
        return k_G

    @partial(jax.jit, static_argnums=(0,))
    def k_g_fu_NN(self, params,Data):
        k_G = self.k_g_fu_ana(params, Data)
        NN  = self.k_g_NN(params,Data, k_G)
        return NN

class C0_solver():
    def __init__(self, args, models) -> None:
        self.get_C0 = jax.tree_util.Partial(self.C0_coble)

    @partial(jax.jit, static_argnums=(0,))
    def C0_coble(self, params,Data):
        '''
        In coble, C0 ~ D0 * Ω * (geometric factors)
        D0 is moved into the diffusion
        Ω is the atomic volume
        geometric factors depend on the grain size and shape
        '''
        # Grain-boundary diffusion
        V_m = Data['M_base'] / Data['rho_base']
        # V_m = Data['M_ThO2'] / Data['rho_ThO2']
        # atomic_vol = V_m / Data['N_A']
        # C0 = atomic_vol
        C0 = V_m

        return C0,0
    

class SIF_solver():
    def __init__(self, args, models) -> None:
        if args['learn_N_SIF']:
            self.get_SIF = jax.tree_util.Partial(self.SIF_NN)
            self.SIF_corrNN = jax.tree_util.Partial(models['SIF'].apply)
        else:
            self.get_SIF = jax.tree_util.Partial(self.SIF_analytical)

    @partial(jax.jit, static_argnums=(0,))
    def SIF_analytical(self, params,Data):
        # rho = jnp.clip(Data['density'], 0.01, 0.999)
        # SIF = jnp.sqrt(1-rho)
        # # SIF = (1-rho)
        # return SIF
        return Data['density']*0.
    
    @partial(jax.jit, static_argnums=(0,))
    def SIF_NN(self, params,Data):
        SIF = self.SIF_analytical(params, Data)
        NN  = self.SIF_corrNN(params,Data, SIF)
        # return SIF * NN
        return NN