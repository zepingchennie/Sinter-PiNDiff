import jax
import jax.numpy as jnp
import haiku as hk

from solver.NN_solver.NN_utils import MLP, MLP_dropout


class MLP_Net():
    def __init__(self, layers = [4, 4,8,1], dropout_rate = 0.) -> None:
        self.input_size = layers[0]
        self.DbinModel = hk.transform(lambda x: MLP(layers[1:], activation=['elu',None])(x))

    def get_NNparams(self, NNparams, key=42):
        self.seq = hk.PRNGSequence(key)
        representative_input = jnp.ones((self.input_size,))
        params = self.DbinModel.init(next(self.seq), representative_input)
        NNparams['value']['D_rho'] = params
        NNparams['order']['D_rho'] = 0.
        return NNparams

    def get_order(self, params):
        return params['NN']['order']['D_rho']


    def apply(self,params,Data,Deff):
        T = jnp.expand_dims(Data['Temperature']/params['norm']['T_order'],-1)    
        T_r = jnp.expand_dims(jnp.log10(Data['ramp_rate']/params['norm']['ramp_order']),-1)    
        log_Deff = jnp.expand_dims(jnp.log10(jnp.maximum(Deff, 1e-50)),-1)
        x = jnp.concatenate((T,T_r,log_Deff), axis=-1)

        y = self.DbinModel.apply(params['NN']['value']['D_rho'], None,  x)
        y = y.reshape(x.shape[:-1])
        y = jax.nn.softplus(y + 0.5413) * jnp.maximum(Deff, 1e-50)
        return y