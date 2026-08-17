import jax
import jax.numpy as jnp
import haiku as hk

from solver.NN_solver.NN_utils import MLP, MLP_dropout


class MLP_Net():
    def __init__(self, layers = [1 ,8,1], dropout_rate = 0.) -> None:
        self.input_size = layers[0]
        self.SIFModel = hk.transform(lambda x: MLP(layers[1:], activation=['elu',None])(x))

    def get_NNparams(self, NNparams, key=1337):
        self.seq = hk.PRNGSequence(key)
        representative_input = jnp.ones((self.input_size,))
        params = self.SIFModel.init(next(self.seq), representative_input)
        NNparams['value']['SIF'] = params
        NNparams['order']['SIF'] = 0.
        return NNparams
    
    def apply(self,params,Data,SIF):
        s = jnp.expand_dims(SIF,-1)
        rho = jnp.expand_dims(Data['density']/params['norm']['density_order'],-1)
        x = jnp.concatenate((s,rho), axis=-1)

        # x = jnp.expand_dims(Data['density']/params['norm']['density_order'],-1)

        y = self.SIFModel.apply(params['NN']['value']['SIF'], None,  x)
        y = y.reshape(x.shape[:-1])
        # y = jax.nn.sigmoid(y)
        # y = jnp.power(10.0, y) * SIF
        
        # Tightly bound the NN output using tanh to prevent large deviations from the analytical SIF.
        # This constrains the modifier to be between 0.9 and 1.1 times the analytical SIF.
        y = SIF * (1.0 + 0.1 * jax.nn.tanh(y))
        return y