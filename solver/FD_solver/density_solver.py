import jax
import jax.numpy as jnp
from functools import partial
import jax
import jax.numpy as jnp
from jax import vmap, lax


class Density_Solver:
    def get_density_dot(self, params, Data):
        grain = Data['grain']
        num = Data['C0'] * Data['D_rho'] * jnp.tanh((1.0 - Data['density']) / 0.05)
        den = jnp.power(grain, Data['m']) * Data['Ru'] * Data['Temperature']
        rdensity_dot = num / den
        return rdensity_dot

    def Euiler_step_density(self, params,Data):
        rdensity_dot = self.get_density_dot(params,Data)
        density = Data['density'] + Data['dt'] * rdensity_dot
        return density
        
    def stepintime_density(self, params,Data):
        return self.Euiler_step_density(params,Data)    