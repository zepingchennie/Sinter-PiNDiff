import jax
import jax.numpy as jnp
from functools import partial

class Porosity_Solver:
    def Euiler_step_porosity(self, params,Data):
        return (1 - Data['density'])

    def stepintime_porosity(self, params, Data):
        return self.Euiler_step_porosity(params,Data)