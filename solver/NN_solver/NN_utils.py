"""Network input scalings and the residual network (MLP) of the Sinter-PiNDiff closures and both baselines."""
import jax
import jax.numpy as jnp
import haiku as hk


def temperature_input(T, norm):
    """Network temperature input T/T_order from T [K] and params['norm'] (T_order 1000; Sinter-PiNDiff closures, MLP,
    ResNet)."""
    return T / norm['T_order']


def dopant_input(x, norm):
    """Network composition input sqrt(x/x_dopant_order) from the dopant content x [mol%] (Sinter-PiNDiff closures,
    MLP, ResNet). The Classical fit uses the same coordinate unscaled (dopant_coordinate)."""
    return jnp.sqrt(x / norm['x_dopant_order'])


def dopant_coordinate(x):
    """Composition coordinate of the Classical fit (ln D, ln k, Q linear in it): sqrt(x) [mol%^0.5]."""
    return jnp.sqrt(x)


def density_input(rho, norm):
    """Network density input rho/density_order (density_order 1)."""
    return rho / norm['density_order']


def closure_features(Data, norm, inputs):
    """Input vector [..., len(inputs)] of a Sinter-PiNDiff closure, in the order of `inputs` (a subset of
    ('T', 'rho', 'x'), always in that order; solver/initializer.py::closure_inputs). YAML rho_in_D / rho_in_k drop 'rho';
    'x' (the dopant content, fed as sqrt(x/x_dopant_order)) only for the doped materials."""
    feats = {'T':   lambda: temperature_input(Data['Temperature'], norm),
             'rho': lambda: density_input(Data['density'], norm),
             'x':   lambda: dopant_input(Data['x_dopant'], norm)}
    return jnp.stack([feats[name]() for name in inputs], axis=-1)


def activation_fu(activation):
    """jax.nn activation function by name; None for any other name."""
    if activation == 'softplus':
        return jax.nn.softplus
    elif activation == 'leaky_relu':
        return jax.nn.leaky_relu
    elif activation == 'elu':
        return jax.nn.elu
    elif activation == 'relu':
        return jax.nn.relu
    elif activation == 'sigmoid':
        return jax.nn.sigmoid
    elif activation == 'tanh':
        return jax.nn.tanh


class lblock(hk.Module):
    """Residual block of width hidd_size: x + LayerNorm(Linear(act(Linear(x)))). The class name sets the
    parameter names in saved checkpoints."""
    def __init__(self, hidd_size, activation):
        super().__init__()
        self.net = hk.Sequential([
            hk.Linear(hidd_size),
            activation_fu(activation),
            hk.Linear(hidd_size),
        ])
        self.ln = hk.LayerNorm(axis=-1,
                      create_scale=True,
                      create_offset=True,)
    
    def __call__(self, x):
        return self.ln(self.net(x)) + x

class MLP(hk.Module):
  """Residual network: Linear(hidd_size[0]), then for each later width w a residual block, the activation and
  Linear(w). hidd_size[0] is the width of the input projection (not the number of inputs); the last entry is the
  number of outputs. The final Linear is zero-initialized, so the output is 0 at initialization.
  activation[0]: hidden activation, leaky ReLU by default (MLP and ResNet baselines; the closures pass ELU).
  activation[1]: optional output activation, None in every model. The class name sets the parameter names in
  saved checkpoints."""

  def __init__(self, hidd_size, activation=['leaky_relu',None]):
    super().__init__()
    self.hidd_size = hidd_size
    mlp = [hk.Linear(hidd_size[0])]
    for i in range(len(hidd_size)-1):
        mlp.append(lblock(hidd_size[i], activation[0]))
        mlp.append(activation_fu(activation[0]))
        if i == len(hidd_size) - 2:
            mlp.append(hk.Linear(hidd_size[i+1], w_init=hk.initializers.Constant(0.0), b_init=hk.initializers.Constant(0.0)))
        else:
            mlp.append(hk.Linear(hidd_size[i+1]))
    if activation[1]:
        mlp.append(activation_fu(activation[1]))
    self.mlp = hk.Sequential(mlp)

  def __call__(self, x):
    return self.mlp(x)
