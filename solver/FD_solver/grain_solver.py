"""Grain-growth rate dG/dt = k_g / G^p and its explicit Euler step. G [m]; k_g [m^3/s]: grain-growth closure;
p = 2 (YAML), i.e. a cubic law G^3 = G0^3 + 3 k t for constant k.
"""
import jax.numpy as jnp


class Grain_Solver:
    """Mixin of Sintering_Solver; params is not used."""
    def get_grain_dot(self, params, Data):
        """dG/dt [m/s] at the current state in Data."""
        grain_dot = Data['k_g'] / jnp.power(Data['grain'],Data['p'])
        return grain_dot

    def Euiler_step_grain(self, params,Data):
        """Grain size after one explicit Euler step of length Data['dt']."""
        grain_dot = self.get_grain_dot(params,Data)
        return Data['grain'] + Data['dt'] * grain_dot

    def stepintime_grain(self, params,Data):
        """Grain size at the next time node."""
        return self.Euiler_step_grain(params,Data)
