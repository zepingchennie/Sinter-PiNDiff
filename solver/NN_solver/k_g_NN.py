import jax
import jax.numpy as jnp
import haiku as hk

from solver.NN_solver.NN_utils import MLP, MLP_dropout
# from utils.utils import get_params


class MLP_Net():
    def __init__(self, layers = [4, 4,8,1], dropout_rate = 0.) -> None:
        self.input_size = layers[0]
        self.D_D_Model = hk.transform(lambda x: MLP(layers[1:], activation=['elu',None])(x))

    def get_NNparams(self, NNparams, key=42):
        self.seq = hk.PRNGSequence(key)
        representative_input = jnp.ones((self.input_size,))
        params = self.D_D_Model.init(next(self.seq), representative_input)
        # Laha Kang
        # out_order = -16.
        # Laha paper
        out_order = -20.
        # out_order = -14.
        # out_order = -15.
        NNparams['value']['k_g'] = params
        NNparams['order']['k_g'] = out_order
        return NNparams

    def get_order(self, params):
        return params['NN']['order']['k_g']

    def apply(self,params,Data):
        # T = jnp.expand_dims(Data['Temperature']/params['norm']['T_order'],-1)    
        # g = jnp.expand_dims(Data['grain']/params['norm']['grain_order'],-1)
        # rho = jnp.expand_dims(Data['density']/params['norm']['density_order'],-1)
        # x = jnp.concatenate((T,T_h), axis=-1)

        x = jnp.expand_dims(Data['Temperature']/params['norm']['T_order'],-1)
        
        y = self.D_D_Model.apply(params['NN']['value']['k_g'], None,  x)
        y = y.reshape(x.shape[:-1])
        y = jnp.exp(-jax.nn.leaky_relu(y, negative_slope=0.5)) * 10**Data['k_order']
        return y 