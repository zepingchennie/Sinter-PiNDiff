"""Initial state of every case (get_IC_BC) and the rollout over the sintering cycles listed in nSec.

Every configuration has one cycle. The loop over further cycles is vestigial and would not continue from the end
of the previous cycle: get_IC_BC uses the grid and time grid of the first cycle, and every cycle starts from the
same initial state.
"""
import jax.numpy as jnp
from solver.sintering_solver import Sintering_Solver


class MultiSintering_Solver():
    """One Sintering_Solver per cycle in args['nSec'] (one in every configuration), and the initial state shared
    by all models (the MLP and ResNet solvers inherit get_IC_BC)."""

    def __init__(self, args,models) -> None:

        # lx, lz (grid extents) and nSec (cycle durations) have one entry per cycle
        if args['grid_type'] =='Cylindrical2D':
            assert(len(args['lx']) == len(args['lz'])), "the number of geom in lx and lz should be same"
        assert(len(args['nSec']) <= len(args['lx'])), "the len of nSec <= args['lx'] and args['lz']"
        self.nSintering = len(args['nSec'])
        self.Sintering = []
        for iSintering in range(self.nSintering):
            self.Sintering.append(Sintering_Solver(args,models,iSintering))

    def get_IC_BC(self, argsn, Data_exp):
        """Initial state on the 2x2 grid, fields of shape (case, nx, nz) with all cells equal, case axis in
        case_list order: density = the t = 0 observation, grain = YAML grain0 [m], Temperature = hold
        temperature [K], x_dopant / x_base [mol%]. Data also carries every non-string setting (argsn), the grid
        and the time grid into the rollout."""
        Data = {**argsn}
        Data.update(self.Sintering[0].Grid_var)
        Data.update(self.Sintering[0].Sintering_var)

        Data['batch'] = len(Data_exp['case_list'])

        # OptCond = {case: {'T': hold temperature [C], 'idx': position on the case axis}}; merged into the periodic
        # Datamt_epoch files only (trainer.py)
        OptCond = {}
        Temperature1 = []
        x_dopant = []
        x_base = []
        # D_rho and C0 are placeholders: the Sinter-PiNDiff rollout evaluates the closures before the first step
        Data['D_rho']       = jnp.ones([Data['batch'], *Data['grid_shape']])
        Data['grain']       = jnp.ones([Data['batch'], *Data['grid_shape']]) * Data['grain0']
        Data['C0']          = jnp.ones([Data['batch'], *Data['grid_shape']])
        Data['density']     = jnp.ones([Data['batch'], *Data['grid_shape']])
        Data['porosity_IC'] = jnp.ones([Data['batch'], *Data['grid_shape']])

        for i,case in enumerate(Data_exp['case_list']):
            Temperature1.append(Data_exp[case]['Temperature']*jnp.ones(Data['grid_shape'])+273)   # isothermal hold, K
            x_dopant.append(Data_exp[case]['x_dopant']*jnp.ones(Data['grid_shape']))
            x_base.append(Data_exp[case]['x_base']*jnp.ones(Data['grid_shape']))

            Data['density']     = Data['density'].at[i].set(Data_exp[case]['rho_t'][0,1])   # t = 0 row: green density
            # porosity_IC = 1 - rho0
            Data['porosity_IC'] = Data['porosity_IC'].at[i].set(Data['porosity_IC'][i] * (1 - (Data['density'][i] )))
            OptCond[case] = {}
            OptCond[case]['T']   = Data_exp[case]['Temperature']
            OptCond[case]['idx'] = i

        Data['OptCond']     = OptCond
        Data['Temperature'] = jnp.array(Temperature1)
        Data['porosity']    = jnp.copy(Data['porosity_IC'])     # vestigial: not evolved, stored only
        Data['x_dopant']    = jnp.array(x_dopant)
        Data['x_base']      = jnp.array(x_base)
        Data['J'] = jnp.ones((Data['batch'], *Data['grid_shape']))    # vestigial volume ratio: stays 1, stored only

        # axisymmetric cell volumes [m^3], used only for the stored Mass; they sum to the cylinder volume pi lx^2 lz
        r_nodes = Data['grid_r'][:, 0]      # (nx,)
        z_nodes = Data['grid_z'][0, :]      # (nz,)
        r_edges = jnp.concatenate([
            r_nodes[:1]*0,
            0.5 * (r_nodes[1:] + r_nodes[:-1]),
            r_nodes[-1:]
        ])
        z_edges = jnp.concatenate([
            z_nodes[:1]*0,
            0.5 * (z_nodes[1:] + z_nodes[:-1]),
            z_nodes[-1:]
        ])
        area_shell = jnp.pi * (r_edges[1:]**2 - r_edges[:-1]**2)   # (nx,)
        dz_width   = (z_edges[1:] - z_edges[:-1])                  # (nz,)
        Data['cell_dV'] = area_shell[:, None] * dz_width[None, :]
        return Data

    def multi_sintering_scan(self, params,Data_IC_BC):
        """Rollout of all cases for one member: every stored field gets a leading time axis (nsteps + 1 nodes).
        Further cycles (vestigial) would be appended along that axis."""
        Datat = self.Sintering[0].sintering_solver_scan(params,Data_IC_BC)
        for iSintering in range(1,self.nSintering):
            Datat_next = self.Sintering[iSintering].sintering_solver_scan(params,Data_IC_BC)
            for key in list(Data_IC_BC['store_keys'].keys()):
                Datat[key] = jnp.concatenate((Datat[key],Datat_next[key]))
        return Datat
