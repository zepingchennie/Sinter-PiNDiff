"""MLP baseline: a direct map (t, T, x, rho0, G0) -> (rho, G) evaluated at every time-grid node, with no
step-to-step coupling. The network is NN_utils.MLP (leaky-ReLU activations), parameter-matched to the two
Sinter-PiNDiff closures.
"""
import jax
import jax.numpy as jnp
import haiku as hk
from functools import partial
from solver.multi_sintering_solver import MultiSintering_Solver
from solver.NN_solver.NN_utils import MLP, temperature_input, density_input, dopant_input
import numpy as np
from utils.utils import time_grid

# Hidden widths per material, parameter-matched to the two Sinter-PiNDiff closures [d, 32, 8, 1] (k_g) and
# [d, 64, 16, 1] (D_rho), d = 3 for Han/Laha and 2 for Gupta. The MLP has 5 inputs for every material, so the
# widths differ by material rather than by input count. The first entry is the width of the input projection,
# not the number of inputs.
MLP_LAYERS = {'Han':   [5, 58, 36, 12, 2],      # 13,074 parameters
              'Laha':  [5, 58, 36, 12, 2],      # 13,074 parameters
              'Gupta': [4, 55, 40, 11, 2]}      # 12,978 parameters

class MLP_Net(hk.Module):
    """Named wrapper: the module name sets the parameter names in saved checkpoints."""
    def __init__(self, layers):
        super().__init__()
        self.mlp = MLP(layers)

    def __call__(self, x):
        return self.mlp(x)

def build_mlp_forward(layers):
    """Haiku forward function of the MLP baseline."""
    def forward(x):
        net = MLP_Net(layers)
        return net(x)
    return forward

class MLPSolverModel:
    """hk.transform of the MLP baseline network with the widths of args['ExpData_name']."""
    def __init__(self, args):
        self.net = hk.transform(build_mlp_forward(MLP_LAYERS[args['ExpData_name']]))

    def get_NNparams(self, NNparams, key):
        # One row per case: time, temperature, dopant content (sqrt-scaled), initial density, initial grain size.
        dummy_x = jnp.zeros((1, 5))
        params = self.net.init(key, dummy_x)
        NNparams['value']['mlp'] = params
        # 'order' entry: zeros, kept for the parameter layout shared with Sinter-PiNDiff (trained with learning rate 0)
        NNparams['order']['mlp'] = jax.tree_util.tree_map(lambda x: jnp.zeros_like(x), params)
        return NNparams

class MLP_Solver(MultiSintering_Solver):
    """Rollout of the MLP baseline, saved in the Sinter-PiNDiff layout."""
    def __init__(self, args, models) -> None:
        # builds the Sinter-PiNDiff solver (with the DummyNN closures of trainer_mlp.py), used only for the grid
        # and the initial state (get_IC_BC)
        super().__init__(args, models)
        self.mlp_model = models['mlp']
        self.net_apply = self.mlp_model.net.apply

        self.Sintering_var = {}
        time = time_grid(args)                          # log-graded grid (utils.time_grid)
        self.Sintering_var['time'] = jnp.asarray(time)
        self.Sintering_var['dts']  = jnp.asarray(np.append(np.diff(time), 0.))   # last step's result is not stored
        self.t_order = float(args['nSec'][0])
        self.Sintering_var['store_keys']  = {k:0 for k in ['D0_param','Q_rho_param','k0_param','Q_G_param','D_rho','k_g','Mass','C0','Temperature','density','gbl_porosity', 'gbl_density','grain','porosity','Error','time','J','x_dopant','x_base']}

    def get_IC_BC(self, argsn, Data_exp):
        """Initial state of MultiSintering_Solver.get_IC_BC, with this solver's store_keys (the same keys)."""
        Data = super().get_IC_BC(argsn, Data_exp)
        Data['store_keys'] = self.Sintering_var['store_keys']
        return Data

    def predict(self, params, t, Temperature, x_dopant, rho0, G0):
        """Direct map (t, T, x_dopant, rho0, G0) [batch] -> (density, grain) at time t, [batch, 2].
        Inputs scaled by the Sinter-PiNDiff orders (params['norm']), time by the simulated duration nSec.
        Output head of the Sinter-PiNDiff closures (D_rho_NN.py, k_g_NN.py), exp(-leaky_relu(y, 0.5)) * order, with the
        input-normalization orders as output scales (density 1; grain 1e-6 m, 1e-5 m for Gupta)."""
        x = jnp.stack([t / self.t_order,
                       temperature_input(jnp.mean(Temperature, axis=(1,2)), params['norm']),
                       dopant_input(jnp.mean(x_dopant, axis=(1,2)), params['norm']),
                       density_input(rho0, params['norm']),
                       G0 / params['norm']['grain_order']], axis=1)
        y = self.net_apply(params['NN']['value']['mlp'], None, x)    # [batch, 2]
        h = jnp.exp(-jax.nn.leaky_relu(y, negative_slope=0.5))
        return jnp.stack([h[:, 0] * params['norm']['density_order'], h[:, 1] * params['norm']['grain_order']], axis=1)

    def multi_sintering_scan(self, params, Data_IC_BC):
        """Rollout of all cases for one member. Node 0 stores the initial state; node n + 1 stores the prediction
        at time t_(n+1) from the hold conditions and the initial state."""

        @jax.checkpoint
        @jax.jit
        def step_time_loop(carry, dt, params):
            Data = carry
            Data['dt'] = dt                                  # this step's size on the graded grid

            gbl_density = jnp.mean(Data['density'], axis=(1,2))
            grain = Data['grain']

            # zeros and copies that keep the Sinter-PiNDiff saved layout
            z_field = jnp.zeros_like(Data['density'])
            z_gbl = jnp.zeros_like(gbl_density)
            z_scalar = jnp.zeros((1,))
            store = {
                'density': Data['density'],
                'gbl_density': gbl_density,
                'grain': grain,
                'Error': jnp.zeros_like(gbl_density),
                'Temperature': Data['Temperature'],
                'x_dopant': Data['x_dopant'],
                'x_base': Data['x_base'],
                'D0_param': z_scalar,
                'Q_rho_param': z_scalar,
                'k0_param': z_scalar,
                'Q_G_param': z_scalar,
                'D_rho': z_field,
                'k_g': z_field,
                'Mass': z_gbl[jnp.newaxis],
                'C0': z_field,
                'gbl_porosity': z_gbl,
                'porosity': z_field,
                'J': z_field,
            }

            # State at the next node as a direct function of time, hold conditions and the initial state: the
            # predicted state is not fed back, so steps are independent (no step-to-step coupling).
            t = jnp.full_like(gbl_density, Data['current_time'] + Data['dt'])   # time of the node being predicted
            pred = self.predict(params, t, Data['Temperature'], Data['x_dopant'], Data['rho0'], Data['G0'])
            pred_density, pred_grain = pred[:, 0], pred[:, 1]

            Data['density'] = jnp.broadcast_to(pred_density[:, None, None], Data['density'].shape)
            Data['grain'] = jnp.broadcast_to(pred_grain[:, None, None], Data['grain'].shape)
            Data['current_time'] = Data['current_time'] + Data['dt']

            return Data, store

        Data_IC_BC['rho0'] = jnp.mean(Data_IC_BC['density'], axis=(1,2))   # initial state, constant through the scan
        Data_IC_BC['G0']   = jnp.mean(Data_IC_BC['grain'], axis=(1,2))
        Data_IC_BC['current_time'] = 0.0
        Data_IC_BC['dt'] = self.Sintering_var['dts'][0]     # carry structure: overwritten every step
        step_time_loopfu = partial(step_time_loop, params=params)
        _, Datat = jax.lax.scan(step_time_loopfu, init=Data_IC_BC, xs=self.Sintering_var['dts'])
        Datat['time'] = self.Sintering_var['time']
        return Datat
