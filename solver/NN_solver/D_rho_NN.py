import jax
import jax.numpy as jnp
import haiku as hk

from solver.NN_solver.NN_utils import MLP, MLP_dropout
# from utils.utils import get_params


class MLP_Net():
    def __init__(self, layers = [4, 4,8,1], dropout_rate = 0.) -> None:
        self.input_size = layers[0]
        self.DbinModel = hk.transform(lambda x: MLP(layers[1:], activation=['elu',None])(x))

    def get_NNparams(self, NNparams, key=42):
        self.seq = hk.PRNGSequence(key)
        representative_input = jnp.ones((self.input_size,))
        params = self.DbinModel.init(next(self.seq), representative_input)
        out_order = -15.
        NNparams['value']['D_rho'] = params
        NNparams['order']['D_rho'] = out_order
        return NNparams

    def get_order(self, params):
        return params['NN']['order']['D_rho']

    def apply(self,params,Data):
        # x = jnp.expand_dims(Data['Temperature']/params['norm']['T_order'],-1)    
        
        T = jnp.expand_dims(Data['Temperature']/params['norm']['T_order'],-1)    
        g = jnp.expand_dims(Data['grain']/params['norm']['grain_order'],-1)
        rho = jnp.expand_dims(Data['density']/params['norm']['density_order'],-1)
        x = jnp.concatenate((T,rho,g), axis=-1)

        y = self.DbinModel.apply(params['NN']['value']['D_rho'], None,  x)
        y = y.reshape(x.shape[:-1])
        y = jnp.exp(-jax.nn.leaky_relu(y, negative_slope=0.5)) * 10**Data['Deff_order']

        return y 
    

    # def apply(self,params,Data,Deff):
    #     T = jnp.expand_dims(Data['Temperature']/params['norm']['T_order'],-1)    
    #     Deff = jnp.expand_dims(Deff/(1.e-4),-1)
    #     x = jnp.concatenate((T,Deff), axis=-1)

    #     y = self.DbinModel.apply(params['NN']['value']['D_rho'], None,  x)
    #     y = y.reshape(x.shape[:-1])
    #     y = jnp.exp(-jax.nn.leaky_relu(y, negative_slope=0.5)) * 10**(Data['Deff_order']-5)

    #     return y     