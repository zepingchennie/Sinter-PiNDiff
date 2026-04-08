import jax
import jax.numpy as jnp
from functools import partial
import jax
import jax.numpy as jnp
from jax import vmap, lax


class Grain_Solver:
    def get_grain_dot(self, params, Data):
        grain_dot = Data['k_g'] / jnp.power(Data['grain'],Data['p'])
        return grain_dot

    def Euiler_step_grain(self, params,Data):
        grain_dot = self.get_grain_dot(params,Data)
        return Data['grain'] + Data['dt'] * grain_dot

    def stepintime_grain(self, params,Data):
        return self.Euiler_step_grain(params,Data)