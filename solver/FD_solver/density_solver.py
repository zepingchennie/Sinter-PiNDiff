"""Densification rate and its explicit Euler step:

    drho/dt = C0 psi(rho) D_rho / (G^m R T),   psi(rho) = tanh((1 - rho)/0.05)

rho: relative density; C0 [m^3/mol]: molar volume; D_rho [J/s]: densification closure; G [m]: grain size;
m: grain-size exponent (YAML, 3); R [J/(mol K)]; T [K]. psi is above 0.96 below rho = 0.9, 0 at full density and
negative above it, which pulls an overshoot back to rho = 1.
"""
import jax.numpy as jnp


class Density_Solver:
    """Mixin of Sintering_Solver; params is not used."""
    def get_density_dot(self, params, Data):
        """drho/dt [1/s] at the current state in Data."""
        grain = Data['grain']
        num = Data['C0'] * Data['D_rho'] * jnp.tanh((1.0 - Data['density']) / 0.05)    # psi(rho), width 0.05
        den = jnp.power(grain, Data['m']) * Data['Ru'] * Data['Temperature']
        rdensity_dot = num / den
        return rdensity_dot

    def Euiler_step_density(self, params,Data):
        """Density after one explicit Euler step of length Data['dt']."""
        rdensity_dot = self.get_density_dot(params,Data)
        density = Data['density'] + Data['dt'] * rdensity_dot
        return density

    def stepintime_density(self, params,Data):
        """Density at the next time node."""
        return self.Euiler_step_density(params,Data)
