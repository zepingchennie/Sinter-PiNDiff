"""Densification closure D_nn(T, rho, x) of Sinter-PiNDiff: D_rho [J/s] in drho/dt = C0 psi(rho) D_rho / (G^m R T)."""
import jax
import jax.numpy as jnp
import haiku as hk

from solver.NN_solver.NN_utils import MLP, closure_features


class MLP_Net():
    """Closure network D_nn: inputs (T, rho, x) or a subset (initializer.closure_inputs), NN_utils.MLP with ELU
    activations, positive output head. A plain class, not a Haiku module (mlp_solver.MLP_Net is a different
    class of the same name)."""
    def __init__(self, layers = [3, 4, 8, 1], inputs = ('T', 'rho', 'x')) -> None:
        # layers = [number of inputs, hidden widths..., 1]; Initializer passes [inputs, 64, 16, 1] (the default
        # is not used)
        # inputs: subset of ('T', 'rho', 'x') in that order (solver/initializer.py::closure_inputs)
        self.inputs = tuple(inputs)
        if layers[0] != len(self.inputs):
            raise ValueError(f"layers[0] = {layers[0]} does not match inputs {self.inputs}")
        self.input_size = layers[0]
        # hk.transform of NN_utils.MLP(layers[1:]); the module names set the parameter names in checkpoints
        self.DbinModel = hk.transform(lambda x: MLP(layers[1:], activation=['elu',None])(x))

    def get_NNparams(self, NNparams, key=42):
        """Initialize the weights from the PRNG key into NNparams['value']['D_rho']."""
        self.seq = hk.PRNGSequence(key)
        representative_input = jnp.ones((self.input_size,))
        params = self.DbinModel.init(next(self.seq), representative_input)
        NNparams['value']['D_rho'] = params
        # vestigial 'order' entry: not used by apply, trained with learning rate 0; kept for the checkpoint layout
        NNparams['order']['D_rho'] = 0.
        return NNparams

    def apply(self,params,Data):
        """D_rho [J/s] at the state in Data (T [K], density, x_dopant [mol%]), shape of Data['density']."""
        x = closure_features(Data, params['norm'], self.inputs)
        y = self.DbinModel.apply(params['NN']['value']['D_rho'], None,  x)
        y = y.reshape(x.shape[:-1])
        # positive output exp(-leaky_relu(y, 0.5)) * 10**D_NN_order (YAML): 10**D_NN_order at initialization (y = 0,
        # zero-initialized last layer); for y < 0 it grows as exp(|y|/2)
        y = jnp.exp(-jax.nn.leaky_relu(y, negative_slope=0.5)) *10**Data['D_NN_order']
        return y
