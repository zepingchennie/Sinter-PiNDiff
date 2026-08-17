import jax
import jax.numpy as jnp
import haiku as hk

from solver.NN_solver.NN_utils import MLP, MLP_dropout
# from utils.utils import get_params


class MLP_Net():
    def __init__(self, layers = [4,4,8,1], dropout_rate = 0.) -> None:
        self.input_size = layers[0]
        self.D_D_Model = hk.transform(lambda x: MLP(layers[1:], activation=['elu',None])(x))

    def get_NNparams(self, NNparams, key=42):
        self.seq = hk.PRNGSequence(key)
        representative_input = jnp.ones((self.input_size,))
        params = self.D_D_Model.init(next(self.seq), representative_input)
        NNparams['value']['k_g'] = params
        NNparams['order']['k_g'] = 0.
        return NNparams

    def apply(self,params,Data,k_G):
        T = jnp.expand_dims(Data['Temperature']/params['norm']['T_order'],-1)    
        T_r = jnp.expand_dims(jnp.log10(Data['ramp_rate']/params['norm']['ramp_order']),-1)    
        log_k_G = jnp.expand_dims(jnp.log10(jnp.maximum(k_G, 1e-50)),-1)
        x = jnp.concatenate((T,T_r,log_k_G), axis=-1)
        
        y = self.D_D_Model.apply(params['NN']['value']['k_g'], None,  x)
        y = y.reshape(x.shape[:-1])
        y = jax.nn.softplus(y + 0.5413) * k_G
        # y = jnp.exp(-jax.nn.leaky_relu(y, negative_slope=0.5)) * k_G
        # y = jnp.power(10.0, y)  * 10**Data['k_NN_order']#* jnp.maximum(k_G, 1e-50)
        return y