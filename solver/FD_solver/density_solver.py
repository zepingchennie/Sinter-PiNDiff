import jax
import jax.numpy as jnp
from functools import partial
import jax
import jax.numpy as jnp
from jax import vmap, lax


class Density_Solver:
    def get_density_dot(self, params, Data):
        # Lattice diffusion
        # G_for_rho = jax.lax.stop_gradient(Data['grain'])
        G_for_rho = Data['grain0']
        num = Data['C0'] * Data['alpha'] * Data['SIF'] * Data['D_rho']
        den = jnp.power(G_for_rho,Data['m']) * Data['Ru'] * Data['Temperature']
        rdensity_dot = num / den

        return rdensity_dot

    def Euiler_step_density(self, params,Data):
        rdensity_dot = self.get_density_dot(params,Data)
        return Data['density'] + Data['dt'] * rdensity_dot * Data['rho_ThO2']

    def stepintime_density(self, params,Data):
        return self.Euiler_step_density(params,Data)
