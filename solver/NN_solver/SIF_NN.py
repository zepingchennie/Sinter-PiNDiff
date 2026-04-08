import jax
import jax.numpy as jnp
import haiku as hk

from solver.NN_solver.NN_utils import MLP, MLP_dropout
# from utils.utils import get_params


class MLP_Net():
    def __init__(self, layers = [1 ,8,1], dropout_rate = 0.) -> None:
        self.input_size = layers[0]
        self.SIFModel = hk.transform(lambda x: MLP(layers[1:], activation=['elu','softplus'])(x))

    def get_NNparams(self, NNparams, key=1337):
        self.seq = hk.PRNGSequence(key)
        representative_input = jnp.ones((self.input_size,))
        params = self.SIFModel.init(next(self.seq), representative_input)
        out_order = 0.
        NNparams['value']['SIF'] = params
        NNparams['order']['SIF'] = out_order
        return NNparams

    def get_order(self, params):
        return params['NN']['order']['SIF']


    # def apply(self,params,Data):
    #     # T_hold = jnp.expand_dims(Data['T_hold']/params['norm']['T_order'],-1)    
    #     # T = jnp.expand_dims(Data['Temperature']/params['norm']['T_order'],-1)    
    #     # g = jnp.expand_dims(Data['grain']/params['norm']['grain_order'],-1)
    #     # rho = jnp.expand_dims(Data['density']/params['norm']['density_order'],-1)
    #     # x = jnp.concatenate((T,T_hold,rho,g), axis=-1)
       
    #     x = jnp.expand_dims(Data['density']/params['norm']['density_order'],-1)

    #     y = self.SIFModel.apply(params['NN']['value']['SIF'], None,  x)
    #     y = y.reshape(x.shape[:-1]) * 10**self.get_order(params)
    #     y = jnp.exp(-jax.nn.leaky_relu(y, negative_slope=0.5)) * 10**self.get_order(params)
    #     return y 
    
    
    def apply(self,params,Data,SIF):
        s = jnp.expand_dims(SIF,-1)
        p = jnp.expand_dims(Data['density']/params['norm']['density_order'],-1)

        x = jnp.concatenate((p,s), axis=-1)

        y = self.SIFModel.apply(params['NN']['value']['SIF'], None,  x)
        y = y.reshape(x.shape[:-1]) * 10**self.get_order(params)
        y = jnp.exp(-jax.nn.leaky_relu(y, negative_slope=0.5)) * 10**self.get_order(params)
        return y 