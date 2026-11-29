"""ResNet baseline.

A residual network predicts the densification and grain-growth rates from the hold conditions and the current state,
and the rates are integrated with explicit Euler on the same time grid as Sinter-PiNDiff (a neural ODE).

- Inputs: the Sinter-PiNDiff closure inputs plus the grain size G, which the closures receive only through the rate
  equations: (T, x_dopant, rho, G) for Al-ZnO (Han) and CaO-ThO2 (Laha), (T, rho, G) for MgO (Gupta, x_dopant = 0).
  Each input is scaled by the same order as in Sinter-PiNDiff (params['norm']).
- Network: NN_utils.MLP, the residual-block network of the Sinter-PiNDiff closures, with leaky-ReLU activations
  (the closures use ELU), parameter-matched to them.
- Output head: that of the closures, exp(-leaky_relu(y, 0.5)) * 10**order. The densification rate is multiplied by
  the same saturation factor psi(rho) = tanh((1 - rho)/0.05) (solver/FD_solver/density_solver.py).
"""
import numpy as np
import jax
import jax.numpy as jnp
import haiku as hk
from functools import partial

from solver.multi_sintering_solver import MultiSintering_Solver
from solver.NN_solver.NN_utils import MLP, temperature_input, density_input, dopant_input
from utils.utils import time_grid

# Hidden widths per input count, parameter-matched to the two Sinter-PiNDiff closures [d, 32, 8, 1] (k_g) and
# [d, 64, 16, 1] (D_rho): (32 d + 2641) + (64 d + 10145) parameters, d = 3 for Han/Laha and 2 for Gupta.
RESNET_LAYERS = {4: [6, 64, 28, 10, 2],     # 13,074 parameters (Han, Laha)
                 3: [6, 58, 36, 10, 2]}     # 12,978 parameters (Gupta)

# Rates at y = 0 (zero-initialized output layer), mid-range of the observed rates in all three systems.
RATE_RHO_ORDER = -4.    # densification rate [1/s]
RATE_G_ORDER   = -9.    # grain-growth rate [m/s]

# Fields saved at every time step. The ResNet produces density, gbl_density and grain; the conditions are copied, and
# the remaining fields are zeros that keep the saved layout of Sinter-PiNDiff (trainer_ResNet.py, plotting scripts).
STORE_KEYS = ['D0_param', 'Q_rho_param', 'k0_param', 'Q_G_param', 'D_rho', 'k_g', 'Mass', 'C0', 'Temperature',
              'density', 'gbl_porosity', 'gbl_density', 'grain', 'porosity', 'Error', 'time', 'J', 'x_dopant', 'x_base']


def resnet_input_dim(args):
    """Number of network inputs: the Sinter-PiNDiff closure inputs (solver/initializer.py) plus G."""
    return 4 if args.get('ExpData_name') in ['Laha', 'Han'] else 3


class ResNet_Net(hk.Module):
    """Named wrapper: the module name sets the parameter names in saved checkpoints."""
    def __init__(self, layers):
        super().__init__()
        self.mlp = MLP(layers)

    def __call__(self, x):
        return self.mlp(x)


def build_resnet_forward(layers):
    """Haiku forward function of the ResNet baseline."""
    def forward(x):
        return ResNet_Net(layers)(x)
    return forward


class ResNetSolverModel:
    """hk.transform of the ResNet baseline network; input_dim = 4 (Han, Laha) or 3 (Gupta)."""
    def __init__(self, args):
        self.input_dim = resnet_input_dim(args)
        self.net = hk.transform(build_resnet_forward(RESNET_LAYERS[self.input_dim]))

    def get_NNparams(self, NNparams, key):
        params = self.net.init(key, jnp.zeros((1, self.input_dim)))
        NNparams['value']['resnet'] = params
        # 'order' entry: zeros, kept for the parameter layout shared with Sinter-PiNDiff (trainer_ResNet.py)
        NNparams['order']['resnet'] = jax.tree_util.tree_map(lambda x: jnp.zeros_like(x), params)
        return NNparams


class ResNet_Solver(MultiSintering_Solver):
    """Rollout of the ResNet baseline, saved in the Sinter-PiNDiff layout."""
    def __init__(self, args, models) -> None:
        super().__init__(args, models)                  # grid and initial state (get_IC_BC), shared with Sinter-PiNDiff
        self.resnet_model = models['resnet']
        self.net_apply = self.resnet_model.net.apply

        time = time_grid(args)                          # log-graded grid (utils.time_grid), as in Sinter-PiNDiff
        self.Sintering_var = {}
        self.Sintering_var['time'] = jnp.asarray(time)
        # one step per stored time: the state is stored before each step, so the last step (dt = 0) only stores t = nSec
        self.Sintering_var['dts']  = jnp.asarray(np.append(np.diff(time), 0.))
        self.Sintering_var['store_keys'] = {k: 0 for k in STORE_KEYS}

    def get_IC_BC(self, argsn, Data_exp):
        """Initial state of MultiSintering_Solver.get_IC_BC, with this solver's store_keys (the same keys)."""
        Data = super().get_IC_BC(argsn, Data_exp)
        Data['store_keys'] = self.Sintering_var['store_keys']
        return Data

    def multi_sintering_scan(self, params, Data_IC_BC):
        """Rollout of all cases for one member: explicit Euler with the predicted rates; the state is stored
        before each step, so node 0 holds the initial state."""

        @jax.checkpoint
        @jax.jit
        def step_time_loop(carry, dt, params):
            Data = carry
            Data['dt'] = dt                             # this step's size on the graded grid

            # Current state (all cells of a sample are identical, so the model is 0-D per sample)
            gbl_density = jnp.mean(Data['density'], axis=(1,2))
            gbl_grain   = jnp.mean(Data['grain'], axis=(1,2))

            z_field  = jnp.zeros_like(Data['density'])
            z_gbl    = jnp.zeros_like(gbl_density)
            z_scalar = jnp.zeros((1,))
            store = {
                'density':      Data['density'],
                'gbl_density':  gbl_density,
                'grain':        Data['grain'],
                'Temperature':  Data['Temperature'],
                'x_dopant':     Data['x_dopant'],
                'x_base':       Data['x_base'],
                'Error':        jnp.zeros_like(gbl_density),
                'D0_param':     z_scalar,
                'Q_rho_param':  z_scalar,
                'k0_param':     z_scalar,
                'Q_G_param':    z_scalar,
                'D_rho':        z_field,
                'k_g':          z_field,
                'Mass':         z_gbl[jnp.newaxis],
                'C0':           z_field,
                'gbl_porosity': z_gbl,
                'porosity':     z_field,
                'J':            z_field,
            }

            # Network inputs: hold conditions and current state, scaled as in Sinter-PiNDiff (params['norm'])
            T     = jnp.mean(Data['Temperature'], axis=(1,2))
            x_dop = jnp.mean(Data['x_dopant'], axis=(1,2))
            T_norm       = temperature_input(T, params['norm'])
            x_dop_norm   = dopant_input(x_dop, params['norm'])
            density_norm = density_input(gbl_density, params['norm'])
            grain_norm   = gbl_grain / params['norm']['grain_order']
            if self.resnet_model.input_dim == 4:
                x = jnp.stack([T_norm, x_dop_norm, density_norm, grain_norm], axis=1)   # [batch, 4]
            else:
                x = jnp.stack([T_norm, density_norm, grain_norm], axis=1)               # [batch, 3]

            # Rates through the Sinter-PiNDiff output head (D_rho_NN.py, k_g_NN.py)
            out = self.net_apply(params['NN']['value']['resnet'], None, x)            # [batch, 2]
            rate_density = jnp.exp(-jax.nn.leaky_relu(out[:, 0], negative_slope=0.5)) * 10**RATE_RHO_ORDER
            rate_grain   = jnp.exp(-jax.nn.leaky_relu(out[:, 1], negative_slope=0.5)) * 10**RATE_G_ORDER

            # Explicit Euler step; psi(rho) on the densification rate
            pred_density = gbl_density + rate_density * Data['dt'] * jnp.tanh((1.0 - gbl_density) / 0.05)
            pred_grain   = gbl_grain + rate_grain * Data['dt']
            Data['density'] = jnp.broadcast_to(pred_density[:, None, None], Data['density'].shape)
            Data['grain']   = jnp.broadcast_to(pred_grain[:, None, None], Data['grain'].shape)

            return Data, store

        Data_IC_BC['dt'] = self.Sintering_var['dts'][0]     # sets the carry structure; overwritten every step
        step_time_loopfu = partial(step_time_loop, params=params)
        _, Datat = jax.lax.scan(step_time_loopfu, init=Data_IC_BC, xs=self.Sintering_var['dts'])
        Datat['time'] = self.Sintering_var['time']
        return Datat
