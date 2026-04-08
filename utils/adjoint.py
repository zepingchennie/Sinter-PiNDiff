import jax
import jax.numpy as jnp
from jax import lax

from utils.utils import dummy_scan_fu

class Adjoint():

    def __init__(self, f_rhs, length) -> None:
        self.f_rhs  = f_rhs
        self.length = length

    def get_layer_solver(self, f, lsolver = 'fwdc', tol=1e-5):

        def fwd_solver(f, z_init):
            z_star = dummy_scan_fu(f, init=z_init, length=self.length)
            return z_star
            
        def fwdc_solver(f, z_init):

            def cond_fun(carry):
                z_prev, z = carry
                return jnp.linalg.norm(z_prev - z) > tol

            def body_fun(carry):
                _, z = carry
                return z, f(z)

            init_carry = (z_init, f(z_init))
            _, z_star = lax.while_loop(cond_fun, body_fun, init_carry)
            return z_star

        def newton_solver(f, z_init):
            f_root = lambda z: f(z) - z
            # g = lambda z: z - jnp.linalg.solve(jax.jacobian(f_root)(z), f_root(z))
            def g(z): 
                f_root_ = lambda z, i: f_root(z)[i]
                for i in range(z.shape[0]):
                    z - jnp.linalg.solve(jax.jacobian(f_root_)(z[i:i+1], i), f_root(z[i:i+1])[i])
            return fwd_solver(g, z_init)

        def anderson_solver(f, z_init, m=5, lam=1e-4, max_iter=self.length, tol=1e-5, beta=1.0):
            x0 = z_init
            x1 = f(x0, None)[0]
            x2 = f(x1, None)[0]
            X = jnp.concatenate([jnp.stack([x0, x1]), jnp.zeros((m - 2, *jnp.shape(x0)))])
            F = jnp.concatenate([jnp.stack([x1, x2]), jnp.zeros((m - 2, *jnp.shape(x0)))])

            res = []
            for k in range(2, max_iter):
                n = min(k, m)
                G = F[:n] - X[:n]
                GTG = jnp.tensordot(G, G, [list(range(1, G.ndim))] * 2)
                H = jnp.block([[jnp.zeros((1, 1)), jnp.ones((1, n))],
                            [ jnp.ones((n, 1)), GTG]]) + lam * jnp.eye(n + 1)
                alpha = jnp.linalg.solve(H, jnp.zeros(n+1).at[0].set(1))[1:]

                xk = beta * jnp.dot(alpha, F[:n]) + (1-beta) * jnp.dot(alpha, X[:n])
                X = X.at[k % m].set(xk)
                F = F.at[k % m].set(f(xk, None)[0])

                res = jnp.linalg.norm(F[k % m] - X[k % m]) / (1e-5 + jnp.linalg.norm(F[k % m]))
                if res < tol:
                    break
            return xk

        if 'fwd' == lsolver:
            return lambda z: fwd_solver(f,z)
        if 'fwdc' == lsolver:
            return lambda z: fwdc_solver(f,z)
        elif 'newton' == lsolver:
            return lambda z: newton_solver(f,z)
        elif 'anderson' == lsolver:
            return lambda z: anderson_solver(f,z)


    def fixed_point_layer0(self, params, Data, **args):

        z_init = Data['molarity']
        b, nx,ny = z_init.shape
        z_init   = z_init.reshape(b,nx*ny)

        f_z = lambda z: self.f_rhs(params, Data, z)
        
        z1d = self.get_layer_solver(f_z, **args)(z_init)
        z_star = z1d.reshape(b,nx,ny)
        return z_star

    def get_fixed_point_layer_wgrad(self, lsolver='fwdc', tol=[1e-6, 1e-6]):
        
        @jax.custom_vjp
        def fixed_point_layer_wgrad(params, Data):
            z_star = self.fixed_point_layer0(params, Data, lsolver=lsolver, tol=tol[0])
            return z_star

        def fixed_point_layer_fwd(params, Data):
            z_star = fixed_point_layer_wgrad(params, Data)
            return z_star, (params, Data, z_star)

        def fixed_point_layer_bwd(res, z_star_bar):
            params, Data, z_star = res
            b, nx,ny   = z_star.shape
            z_star     = z_star.reshape(b,nx*ny)
            z_star_bar = z_star_bar.reshape(b,nx*ny)

            _, vjp_a = jax.vjp(lambda params, Data: self.f_rhs(params, Data, z_star), params, Data)
            _, vjp_z = jax.vjp(lambda z: self.f_rhs(params, Data, z), z_star)

            u_f = lambda u: vjp_z(u)[0] + z_star_bar

            return vjp_a(self.get_layer_solver(u_f, lsolver, tol=tol[1])(jnp.zeros_like(z_star)))

        fixed_point_layer_wgrad.defvjp(fixed_point_layer_fwd, fixed_point_layer_bwd)

        return fixed_point_layer_wgrad
