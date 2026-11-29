"""Closures of the rate equations: D_rho (densification, J/s), k_g (grain growth, m^3/s) and C0 (molar volume).

D_rho and k_g are the Sinter-PiNDiff networks (learn_ND_rho, learn_Nk_g) or the Classical Arrhenius fit
(learn_Para). The model is a 0-D ODE system: despite the folder name FD_solver there are no finite differences,
and Reaction_g_Coeff is the grain-growth closure.
"""
import jax
import jax.numpy as jnp
from functools import partial

from utils.utils import get_params
from solver.NN_solver.NN_utils import dopant_coordinate


def get_dopant_slope(params, name):
    """Classical-fit dopant slope `name` (a_D, b_D, a_k, b_k): value * 10**order. Unlike utils.get_params it keeps
    the sign, since the slopes can be negative."""
    return params['Phy']['value'][name] * 10**params['Phy']['order'][name]


class Diffusion_rho_Coeff:
    """Densification closure get_D_rho(params, Data) -> D_rho [J/s]: the network D_nn (learn_ND_rho) or the
    Classical Arrhenius fit (learn_Para)."""
    def __init__(self, args, models) -> None:
        if args['learn_ND_rho']:
            self.get_D_rho = jax.tree_util.Partial(self.D_rho_fu_NN)
            self.D_rho_NN = jax.tree_util.Partial(models['D_rho'].apply)
        elif args['learn_Para']:
            self.get_D_rho = jax.tree_util.Partial(self.Deff_rho_fu_para)
        else:
            raise ValueError("no densification closure: set learn_ND_rho (Sinter-PiNDiff) or learn_Para (Classical)")

    def Deff_rho_fu_para(self, params, Data):
        # Classical effective-parameter fit: ln D and Q shift linearly with x = sqrt(dopant content [mol%])
        # (slopes a_D, b_D). Arrhenius centered at T_ref = params['norm']['T_ref'], so D_opt is D at T_ref
        # (prefactor D0 = D_opt*exp(Q/(R*T_ref))). With x_dopant = 0 this is D0*exp(-Q/RT).
        D_opt = get_params(params, 'D_rho')
        Q_opt = get_params(params, 'Q_rho')
        x     = dopant_coordinate(Data['x_dopant'])   # sqrt(mol%)
        dinvT = 1.0/Data['Temperature'] - 1.0/params['norm']['T_ref']
        Deff  = D_opt * jnp.exp(get_dopant_slope(params, 'a_D')*x
                                - (Q_opt + get_dopant_slope(params, 'b_D')*x)/Data['Ru']*dinvT)
        return Deff

    @partial(jax.jit, static_argnums=(0,))
    def D_rho_fu_NN(self, params,Data):
        """Network closure D_nn(T, rho, x) (solver/NN_solver/D_rho_NN.py)."""
        NN  = self.D_rho_NN(params,Data)
        return NN

class Reaction_g_Coeff:
    """Grain-growth closure get_k_g(params, Data) -> k_g [m^3/s]: the network k_nn (learn_Nk_g) or the Classical
    Arrhenius fit (learn_Para)."""
    def __init__(self, args, models) -> None:
        if args['learn_Nk_g']:
            self.get_k_g = jax.tree_util.Partial(self.k_g_fu_NN)
            self.k_g_NN = jax.tree_util.Partial(models['k_g'].apply)
        elif args['learn_Para']:
            self.get_k_g = jax.tree_util.Partial(self.k_g_fu_para)
        else:
            raise ValueError("no grain-growth closure: set learn_Nk_g (Sinter-PiNDiff) or learn_Para (Classical)")

    def k_g_fu_para(self, params, Data):
        # Classical effective-parameter fit: ln k and Q_G shift linearly with x = sqrt(dopant content [mol%])
        # (slopes a_k, b_k). Arrhenius centered at T_ref = params['norm']['T_ref'], so k0_opt is k at T_ref.
        # With x_dopant = 0 this is k0*exp(-Q_G/RT). No pinning factor: the rate equations are those of
        # Sinter-PiNDiff, and only the closure differs.
        k0_opt = get_params(params, 'k0')
        Qg_opt = get_params(params, 'Q_G')
        x      = dopant_coordinate(Data['x_dopant'])  # sqrt(mol%)
        dinvT  = 1.0/Data['Temperature'] - 1.0/params['norm']['T_ref']
        k_G    = k0_opt * jnp.exp(get_dopant_slope(params, 'a_k')*x
                                  - (Qg_opt + get_dopant_slope(params, 'b_k')*x)/Data['Ru']*dinvT)
        return k_G

    @partial(jax.jit, static_argnums=(0,))
    def k_g_fu_NN(self, params,Data):
        """Network closure k_nn(T, rho, x) (solver/NN_solver/k_g_NN.py)."""
        NN  = self.k_g_NN(params,Data)
        return NN

class C0_solver():
    """C0 of the densification rate; args and models are not used."""
    def __init__(self, args, models) -> None:
        self.get_C0 = jax.tree_util.Partial(self.C0_coble)

    @partial(jax.jit, static_argnums=(0,))
    def C0_coble(self, params,Data):
        '''C0 of the densification rate: the molar volume M_base/rho_base [m^3/mol] (the diffusivity is in D_rho).
        The second output is always 0; it fills the saved 'Error' field.'''
        V_m = Data['M_base'] / Data['rho_base']
        return V_m,0
