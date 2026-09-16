import jax
import jax.numpy as jnp
import haiku as hk
from functools import partial
from solver.multi_sintering_solver import MultiSintering_Solver
from solver.NN_solver.NN_utils import MLP

class ResNet_Net(hk.Module):
    def __init__(self, layers=[5, 128, 64, 32, 2]):
        super().__init__()
        self.mlp = MLP(layers)

    def __call__(self, x):
        return self.mlp(x)

def build_resnet_forward():
    def forward(x):
        net = ResNet_Net()
        return net(x)
    return forward

class ResNetSolverModel:
    def __init__(self, args):
        self.net = hk.transform(build_resnet_forward())
        
    def get_NNparams(self, NNparams, key):
        # Initialize with dummy input of shape [1, 5]
        dummy_x = jnp.zeros((1, 5)) 
        params = self.net.init(key, dummy_x)
        NNparams['value']['resnet'] = params
        NNparams['order']['resnet'] = jax.tree_util.tree_map(lambda x: jnp.zeros_like(x), params)
        return NNparams

class ResNet_Solver(MultiSintering_Solver):
    def __init__(self, args, models) -> None:
        super().__init__(args, models)
        self.resnet_model = models['resnet']
        self.net_apply = self.resnet_model.net.apply

        self.Sintering_var = {}
        ntimes = int(args['nSec'][0]/args['dt'])
        self.Sintering_var['time'] = jnp.arange(ntimes+1)*args['dt']
        self.Sintering_var['store_keys']  = {k:0 for k in ['D0_param','Q_rho_param','k0_param','Q_G_param','D_rho','k_g','Mass','C0','Temperature','density','gbl_porosity', 'gbl_density','grain','porosity','Error','time','J','SIF','ramp_rate','x_dopant','x_base']}
    
    def get_IC_BC(self, argsn, Data_exp=None):
        Data = super().get_IC_BC(argsn, Data_exp)
        Data['store_keys'] = self.Sintering_var['store_keys']
        return Data

    def multi_sintering_scan(self, params, Data_IC_BC):
        batch = Data_IC_BC['batch']
        nx, nz = Data_IC_BC['grid_shape']
        
        @jax.checkpoint
        @jax.jit
        def step_time_loop(carry, _, params):
            Data = carry
            
            # Extract current state to save in store
            gbl_density = jnp.mean(Data['density'], axis=(1,2))
            grain = Data['grain'] 
            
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
                'ramp_rate': Data['ramp_rate'],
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
                'SIF': z_field,
            }
            
            # Prepare inputs for predicting the NEXT step
            T = jnp.mean(Data['Temperature'], axis=(1,2))
            x_dop = jnp.mean(Data['x_dopant'], axis=(1,2))
            x_base = jnp.mean(Data['x_base'], axis=(1,2))
            t = jnp.full_like(gbl_density, Data['current_time'])
            
            # Basic normalization for stable training
            t_norm = t / 36000.0
            T_norm = T / 2000.0
            
            x = jnp.stack([t_norm, T_norm, x_dop, x_base, gbl_density], axis=1) # [batch, 5]
            
            # Predict density and grain using ResNet
            resnet_params = params['NN']['value']['resnet']
            out = self.net_apply(resnet_params, None, x) # [batch, 2]
            
            # Predict rates (d/dt) instead of absolute values
            rate_density = jax.nn.softplus(out[:, 0]) * 1e-4 
            rate_grain = jax.nn.softplus(out[:, 1]) * 1e-9
            
            gbl_grain = jnp.mean(Data['grain'], axis=(1,2))
            pred_density = gbl_density + rate_density * Data['dt'] * jnp.tanh((1.0 - gbl_density) / 0.05)
            pred_grain = gbl_grain + rate_grain * Data['dt']
            
            # Update state for next step
            Data['density'] = jnp.broadcast_to(pred_density[:, None, None], Data['density'].shape)
            Data['grain'] = jnp.broadcast_to(pred_grain[:, None, None], Data['grain'].shape)
            
            # Step time and update temperature
            Data['current_time'] = Data['current_time'] + Data['dt']
            Data['Temperature'] = Data['dt'] * Data['ramp_rate'] + Data['Temperature']
            Data['Temperature'] = jnp.minimum(Data['Temperature'], Data['T_hold'])
            
            return Data, store
            
        Data_IC_BC['current_time'] = 0.0
        step_time_loopfu = partial(step_time_loop, params=params)
        _, Datat = jax.lax.scan(step_time_loopfu, init=Data_IC_BC, xs=None, length=len(self.Sintering_var['time']))
        Datat['time'] = self.Sintering_var['time']
        return Datat
