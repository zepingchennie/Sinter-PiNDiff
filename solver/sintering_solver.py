"""Explicit-Euler rollout of the isothermal rate equations (Sinter-PiNDiff and the Classical fit) on the log-graded
time grid, with the state stored at every node:

    drho/dt = C0 psi(rho) D_rho / (G^m R T)      (FD_solver/density_solver.py)
    dG/dt   = k_g / G^p                           (FD_solver/grain_solver.py)

Stored fields (leading axis = time node n = 0..nsteps; grid fields have shape (case, nx, nz)):
    density, grain [m], gbl_density (cell mean of density, (case,)), Temperature [K], x_dopant, x_base [mol%]:
        the state at node n.
    D_rho [J/s], k_g [m^3/s], C0 [m^3/mol]: the closures used for the step n-1 -> n, i.e. evaluated at the state of
        node n-1. Node 0 holds them at the initial state, so nodes 0 and 1 hold the same values.
    D0_param, Q_rho_param, k0_param, Q_G_param: Classical-fit parameters in SI units (the constant YAML guesses for
        Sinter-PiNDiff).
    porosity, J, gbl_porosity, Mass, Error: vestigial, stored only (see the comments below).
    time [s]: the node times.
"""
import jax
import jax.numpy as jnp
import numpy as np
from functools import partial

from solver.grid_bc import grid
from solver.FD_solver.density_solver import Density_Solver
from solver.FD_solver.grain_solver import Grain_Solver
from solver.FD_solver.FD_solver_utils import Diffusion_rho_Coeff,Reaction_g_Coeff,C0_solver
from utils.utils import get_gbl_porosity, get_params, time_grid


class Sintering_Solver(grid,
                Density_Solver,
                Grain_Solver,
                Diffusion_rho_Coeff,
                Reaction_g_Coeff,
                C0_solver):
    """One sintering cycle, assembled from mixins: the grid (vestigial 2x2 grid with identical cells), the density
    and grain Euler steps, and the closures D_rho, k_g (networks, or the Classical Arrhenius fit) and C0."""

    def __init__(self, args,models,iSintering) -> None:
        grid.__init__(self, args,iSintering)
        Density_Solver.__init__(self)
        Grain_Solver.__init__(self)
        Diffusion_rho_Coeff.__init__(self, args,models)
        Reaction_g_Coeff.__init__(self, args,models)
        C0_solver.__init__(self, args,models)

        self.iSintering = iSintering

        self.Sintering_var = {}
        time = time_grid(args, iSintering)              # log-graded grid (utils.time_grid)
        # node times [s], offset by the durations of the earlier cycles (0 for the single cycle used)
        self.Sintering_var['time'] = jnp.asarray(time + sum([0, *args['nSec']][:iSintering+1]))
        # step n advances time[n] -> time[n+1]; the last step's result is not stored, so its dt is unused
        self.Sintering_var['dts']  = jnp.asarray(np.append(np.diff(time), 0.))
        # fields stored at every node; only the keys are used (same keys in mlp_solver.py, ResNet_solver.STORE_KEYS
        # and the trainers)
        self.Sintering_var['store_keys']  = { 'C0':0,'grain':0, 'porosity':0, 'density':0, 'D_rho':0, 'k_g':0,
                                        'D0_param':0, 'Q_rho_param':0, 'k0_param':0, 'Q_G_param':0,
                                        'gbl_porosity':0, 'gbl_density':0, 'Mass':0, 'Error':0, 'time':0,
                                        'Temperature':0, 'J':0,'x_dopant':0,'x_base':0}

    def step_time(self, params, Data):
        """One explicit Euler step over Data['dt']: evaluate C0, D_rho and k_g at the current state, then advance
        density and grain with them. The closures stay in Data, so the next node stores the values of this state."""

        # C0 'Error' is always 0; kept for the saved 'Error' field
        Data['C0'], Error = self.get_C0(params,Data)
        Data['D_rho']     = self.get_D_rho(params,Data)
        Data['k_g']       = self.get_k_g(params,Data)

        Data['density']   = self.stepintime_density(params,Data)
        Data['grain']     = self.stepintime_grain(params,Data)

        # stored only: porosity is not evolved, so J = 1
        Data['J'] = (1.0 - Data['porosity_IC']) / (1.0 - Data['porosity'])

        return Data, Error

    def sintering_solver_scan(self, params,Data):
        """Rollout of all cases from the initial state Data (get_IC_BC) for one member; returns the stored fields
        with a leading time axis of nsteps + 1 nodes."""

        # jax.checkpoint: recompute each step in the backward pass instead of storing its intermediates
        @jax.checkpoint
        @jax.jit
        def step_time_loop(carry, dt, params):
            Data, Error = carry
            Data['dt'] = dt                                  # this step's size on the graded grid
            gbl_porosity = get_gbl_porosity(Data)            # vestigial: 4 x the cell porosity (utils.get_gbl_porosity)
            rho_b       = Data['density']
            gbl_density = jnp.mean(Data['density'],axis=(1,2))

            dV          = Data['cell_dV'] * Data['J']        # axisymmetric cell volumes [m^3] (J = 1)
            # 'Mass' = sum of density x cell volume [m^3], (batch,); stored only
            mass        = jnp.sum(rho_b * dV, axis=(1,2))    # (batch,)

            store = {'gbl_porosity':gbl_porosity,
                     'gbl_density': gbl_density,
                     'Mass':mass[jnp.newaxis],
                     'Error':Error,
                     # Classical-fit parameters in SI units (the constant YAML guesses for Sinter-PiNDiff)
                     'D0_param':get_params(params,'D_rho'),
                     'Q_rho_param':get_params(params,'Q_rho'),
                     'k0_param':get_params(params,'k0'),
                     'Q_G_param':get_params(params,'Q_G')}

            # the other stored keys are the current Data entries. D_rho, k_g and C0 were set by the previous
            # step_time, i.e. at the previous node's state. 'time' (the whole grid) is replaced after the scan.
            for key in list(self.Sintering_var['store_keys'].keys()):
                if key not in store.keys():
                    store[key] = Data[key]

            Data, Error = self.step_time(params,Data)

            carry = Data, Error
            return carry, store

        # closures at the initial state: they fix the scan carry's keys and are stored at node 0
        Data['C0'], Error = self.get_C0(params,Data)
        Data['D_rho']     = self.get_D_rho(params,Data)
        Data['k_g']       = self.get_k_g(params,Data)
        Data['dt'] = Data['dts'][0]                          # carry structure: dt is overwritten every step
        step_time_loopfu = partial(step_time_loop, params=params)
        _, Datat         = jax.lax.scan(step_time_loopfu, init=(Data, Error), xs=Data['dts'])

        Datat['time'] = Data['time']                         # node times [s]
        return Datat
