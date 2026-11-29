"""Parameters, optimizer, and training and test loops of the ResNet baseline; same protocol and saved layout
as solver/trainer.py (Sinter-PiNDiff), without test-mode plots.

Saved files (pickles in checkpoints/):
    Model_epoch<N>.hdf5            {'params', 'opt_state'} after N updates.
    Datamt_epoch<N>_pytree.hdf5    the rollout computed in epoch N, i.e. with the parameters after N - 1 updates.
    TrainLoss_pytree.hdf5          loss per epoch and member (epochs, members), same convention.
    Datamt_test_epoch<N>_pytree.hdf5  (test mode) the rollout of Model_epoch<N> on every case of the pickle.
"""
import os

import jax
import jax.numpy as jnp
import optax
import pickle
from functools import partial
from jax import value_and_grad

from solver.NN_solver.ResNet_solver import ResNet_Solver, ResNetSolverModel
from solver.labels import label_data_n_loss
from solver.tracking import Tracker
from solver.initializer import get_params_orders
from utils.utils import PyTree
from utils.post_pred import plot_pred_ExpObs

class DummyNN:
    """Stand-in closure: MultiSintering_Solver builds the Sinter-PiNDiff solver (used only for the grid and the
    initial state), which looks up models['D_rho'] and models['k_g']."""
    def apply(self, *args, **kwargs): return 0.0

def Initializer_ResNet(args):
    """Network, per-member parameters and optimizer of the ResNet baseline. Returns (models, opt_fu, params,
    mask_ud, opt_state) as solver/initializer.Initializer, with params = {'NN', 'norm'}."""
    models = {}
    models['resnet'] = ResNetSolverModel(args)
    # Dummy models for MultiSintering_Solver init compatibility
    models['D_rho'] = DummyNN()
    models['k_g'] = DummyNN()

    # Adam, cosine decay from lr to lr*lr_alpha over nepoch (lr, lr_alpha from input/case_setup*.yaml)
    opt2n  = optax.cosine_decay_schedule(args['lr'], decay_steps=args['nepoch'], alpha=args['lr_alpha'])
    Nvopt  = optax.adam(learning_rate=opt2n, eps=1e-30)     # eps ~ 0: step independent of the gradient scale

    # 'order' entries (zeros, not used by the network): SGD with learning rate 0; kept for the parameter layout
    # shared with Sinter-PiNDiff
    Noopt = optax.sgd(learning_rate=0)

    NNparams   = [{'value':{}, 'order':{}} for _ in range(args['no_of_models'])]
    Nopt_state = [{'value':{}, 'order':{}} for _ in range(args['no_of_models'])]

    key = jax.random.PRNGKey(args['seed'])
    for n in range(args['no_of_models']):
        key, subkey = jax.random.split(key)
        NNparams[n] = models['resnet'].get_NNparams(NNparams[n], key=subkey)

        Nopt_state[n]['value'] = Nvopt.init(NNparams[n]['value'])
        Nopt_state[n]['order'] = Noopt.init(NNparams[n]['order'])

    NNparams   = PyTree.stack(NNparams)
    Nopt_state = PyTree.stack(Nopt_state)

    params          = { 'NN':NNparams, 'norm':get_params_orders(args)}   # same input normalization as Sinter-PiNDiff
    opt_fu          = { 'NN': {'value':jax.tree_util.Partial(Nvopt.update), 'order':jax.tree_util.Partial(Noopt.update)} }
    opt_state       = { 'NN': Nopt_state }
    mask_ud         = {}   # unused by the ResNet trainer

    return models, opt_fu, params, mask_ud, opt_state


class Trainer_ResNet(ResNet_Solver, label_data_n_loss):
    """ResNet-baseline trainer: the solver (ResNet_Solver), the data and loss (label_data_n_loss), and the
    training and test loops."""

    def __init__(self, args, models, opt_fu) -> None:
        ResNet_Solver.__init__(self, args, models)
        label_data_n_loss.__init__(self, args)

        # parameter groups stepped every epoch, each with its own optimizer (only the keys are used)
        self.var_list = {0: {'NN': 0, 'value': 0}, 1: {'NN': 0, 'order': 0}}
        self.Par_update_para = jax.tree_util.Partial(self.update_para_fu, opt_fu=opt_fu)

        self.plot_pred = jax.tree_util.Partial(plot_pred_ExpObs, num_cases=3)    # diagnostic plots of the first 3 cases

    def update_para_fu(self, params, grads, opt_state, opt_fu, var):
        """One optimizer step of params[group][entry], var = {group: 0, entry: 0}."""
        var = list(var.keys())
        update, opt_state[var[0]][var[1]] = opt_fu[var[0]][var[1]](grads[var[0]][var[1]], opt_state[var[0]][var[1]])
        params[var[0]][var[1]] = optax.apply_updates(params[var[0]][var[1]], update)
        return params, opt_state

    @partial(jax.jit, static_argnums=(0,))
    def loss_fu(self, params, argsn, Data_IC_BC, Data_Exp):
        """Rollout and loss of one member: data loss (labels.err_with_observables) + L2 term. argsn is not
        used. Returns (loss, (Datat, err))."""
        Datat = self.multi_sintering_scan(params, Data_IC_BC)
        err   = self.err_with_observables(params, Datat, Data_Exp)
        # L2 term: 1e-7 x sum over the weight tensors of mean(w^2)
        err['L2_reg'] = 0
        for w in jax.tree_util.tree_leaves(params['NN']['value']['resnet']):
            err['L2_reg'] += 1e-7*jnp.mean(jnp.square(w))

        err['E_sol_err'] = 0.0      # kept for the err layout shared with Sinter-PiNDiff
        return err['err_total']+err['L2_reg'], (Datat,err)

    @partial(jax.jit, static_argnums=(0,))
    def update_fu(self, params, opt_state, Data_IC_BC, Data_exp, mask_ud, argsn):
        """One update of one member: gradients of loss_fu, then each group of var_list stepped (mask_ud is not
        used). Returns the new params and opt_state, and the loss, rollout and err of the parameters before the
        update."""
        value, grads = value_and_grad(self.loss_fu, has_aux=True)(params, argsn, Data_IC_BC, Data_exp)
        loss, (Datat,err)  = value

        for var in self.var_list:
            params, opt_state = self.Par_update_para(params, grads, opt_state, var=self.var_list[var])

        return params, opt_state, loss, Datat, err

    def extract_ICBC(self, Data_IC_BC, idxs):
        """Data_IC_BC with its per-case fields indexed by idxs. Every caller passes all cases, so the result
        holds the same arrays."""
        mini_batch_ICBC = {}
        for key in Data_IC_BC.keys():
            if key in ['porosity_IC','porosity','density','porosity_pre','Temperature']:   # per-case fields
                mini_batch_ICBC[key] = Data_IC_BC[key][idxs]
            else:
                mini_batch_ICBC[key] = Data_IC_BC[key]
        return mini_batch_ICBC

    def extract_exp(self, Data_exp, idxs):
        """Observations of the cases idxs, keyed 0..N-1 in that order."""
        mini_batch_exp = {}
        # re-keyed 0..N-1: err_with_observables matches the key position to the case axis of the rollout
        for i, idx in enumerate(idxs):
            key = Data_exp['case_list'][idx]
            mini_batch_exp[i] = Data_exp[key]
            mini_batch_exp[i]['case_idx'] = idx    # added to the loaded case dict in place; not read
        return mini_batch_exp

    def train(self, args, argsn, params, opt_state, mask_ud):
        """Train all members together, full batch, from epoch epochstart + 1 to nepoch; returns the final
        params. Saves Model_epoch, Datamt_epoch and TrainLoss every save_model_epoch epochs and at the end."""
        Data_exp         = self.load_data()
        Data_IC_BC       = self.get_IC_BC(argsn, Data_exp = Data_exp)

        idxs       = jnp.arange(len(Data_exp['case_list']))     # all cases: full batch
        mini_batch_ICBC  = self.extract_ICBC(Data_IC_BC, idxs)
        mini_batch_exp   = self.extract_exp(Data_exp, idxs)

        self.update      = jax.tree_util.Partial(self.update_fu, mask_ud=mask_ud, argsn=argsn)
        Datat_tree       = PyTree.set_val(Data_IC_BC['store_keys'], val=0)
        err_tree         = {'E_sol_err':0, 'L2_reg':0, 'err_total':0, 'err_grain':0, 'err_rho':0}
        D_IC_BC_tree     = PyTree.set_val(mini_batch_ICBC, val=None)
        D_exp_tree       = PyTree.set_val(mini_batch_exp, val=None)
        params_tree      = PyTree.set_val(params, val=0)
        opt_state_tree   = PyTree.set_val(opt_state, val=0)
        self.update_vmap = jax.vmap(self.update, in_axes=(params_tree, opt_state_tree, D_IC_BC_tree, D_exp_tree), out_axes=(params_tree, opt_state_tree, 0, Datat_tree, err_tree))
        tracker = Tracker.create(self, args, argsn, params)   # optional scoring of the track_pkl_name cases
        if tracker: tracker(argsn['epochstart'], params)

        TrainLossStore = []
        print('Training ResNet Model')
        for epoch in range(argsn['epochstart']+1, argsn['nepoch']+1):
            # full batch: the same arrays every epoch, one batch, so loss and err are this epoch's per-member values
            loss = 0
            err = err_tree.copy()
            mini_batch_ICBC = self.extract_ICBC(Data_IC_BC, idxs)
            mini_batch_exp  = self.extract_exp(Data_exp, idxs)
            params, opt_state, batch_loss, batch_Datamt, batch_err  = self.update_vmap(params, opt_state, mini_batch_ICBC, mini_batch_exp)
            loss += batch_loss
            if tracker: tracker.step(epoch, params)
            err  = {key: err[key] +  batch_err[key] for key in batch_err.keys()}

            # fields saved in Datamt_epoch*, in the Sinter-PiNDiff layout
            extract_keys = ['D0_param','Q_rho_param','k0_param','Q_G_param','D_rho','k_g','Mass','C0','Temperature','density','gbl_porosity', 'gbl_density','grain','porosity','Error','time','J','x_dopant','x_base']
            Datamt = {k:batch_Datamt[k] for k in extract_keys}

            # this model has no mass: zero placeholder, shape (members, time, case); the test-mode Datamt keeps the
            # rollout's (members, time, 1, case)
            Datamt['Mass'] = jnp.zeros_like(Datamt['gbl_density'])

            # log: epoch | lowest and highest member loss | density and grain terms of the highest-loss member |
            # final density and grain of the last case (member mean)
            sort_idx = loss.argsort()
            print(
                f"{epoch} | "
                f"{loss[sort_idx[0]]:.3e} {loss[sort_idx[-1]]:.3e} | "
                f"rho: {err['err_rho'][sort_idx[-1]]:.3e} "
                f"grain: {err['err_grain'][sort_idx[-1]]:.3e} | "
                f"{jnp.mean(Datamt['density'][:,-1,-1]):.3e} "
                f"{jnp.mean(Datamt['grain'][:,-1,-1]):.3e}"
            )
            TrainLossStore.append(loss)

            # periodic save, also at epoch nepoch - 1. These Datamt_epoch files also hold the OptCond case entries.
            if epoch%args['save_model_epoch'] == 0 or epoch == argsn['nepoch']-1:
                self.save_model(args, argsn, params, opt_state, epoch)
                save_dict = {**Datamt, **Data_IC_BC['OptCond']}
                PyTree.save(save_dict, path = args['ckpt_dir'], name="Datamt_epoch{:d}".format(epoch))
                TrainLossStack = PyTree.stack(TrainLossStore)
                PyTree.save(TrainLossStack, path = args['ckpt_dir'], name="TrainLoss")
                del save_dict, TrainLossStack
                if tracker: tracker.save()

            if epoch%args['plot_train_epoch'] == 0:     # diagnostic plots (utils/post_pred.py)
                self.plot_pred(epoch=epoch, args=args, params=params, Datamt=Datamt, Data_exp=Data_exp, replace=True)

        # final save of the last epoch (replaces a periodic save of the same epoch; Datamt_epoch<nepoch> is then
        # saved without the OptCond entries)
        self.save_model(args, argsn, params, opt_state, epoch)
        TrainLossStore = PyTree.stack(TrainLossStore)
        PyTree.save(Datamt, path = args['ckpt_dir'], name="Datamt_epoch{:d}".format(epoch))
        PyTree.save(TrainLossStore, path = args['ckpt_dir'], name="TrainLoss")
        if tracker: tracker.finish(epoch, params)
        self.plot_pred(epoch=epoch, args=args, params=params, Datamt=Datamt, Data_exp=Data_exp, replace=True)

        return params

    def test(self, args, argsn, params):
        """Roll out every member on every case of the pickle (no update), save
        checkpoints/Datamt_test_epoch<epochstart>_pytree.hdf5."""
        print('Testing ResNet Model')
        Data_exp   = self.load_data()
        Data_IC_BC = self.get_IC_BC(argsn, Data_exp = Data_exp)

        idxs = jnp.arange(len(Data_exp['case_list']))
        mini_batch_ICBC     = self.extract_ICBC(Data_IC_BC, idxs)
        mini_batch_exp      = self.extract_exp(Data_exp, idxs)
        D_IC_BC_tree        = PyTree.set_val(mini_batch_ICBC, val=None)
        D_exp_tree          = PyTree.set_val(mini_batch_exp, val=None)
        Datat_tree          = PyTree.set_val(Data_IC_BC['store_keys'], val=0)
        err_tree            = {'E_sol_err':0, 'L2_reg':0, 'err_total':0, 'err_grain':0, 'err_rho':0}
        params_tree         = PyTree.set_val(params, val=0)
        loss_vmap           = jax.vmap(self.loss_fu, in_axes=(params_tree, None, D_IC_BC_tree, D_exp_tree), out_axes=(0, (Datat_tree,err_tree)))
        loss, (Datamt, err) = loss_vmap(params, argsn, mini_batch_ICBC, mini_batch_exp)
        print(loss)     # test loss per member

        PyTree.save(Datamt, path = args['ckpt_dir'], name="Datamt_test_epoch{:d}".format(argsn['epochstart']))
        return params

    def save_model(self, args, argsn, params, opt_state, epoch):
        """Pickle {'params', 'opt_state'} to checkpoints/Model_epoch<epoch>.hdf5; argsn is not used."""
        print("Saving model parameters")
        path = args['ckpt_dir']+"/Model_epoch{:d}.hdf5".format(epoch)
        with open(path, 'wb') as file:
            save_pytree = { "params":     params,
                            "opt_state":  opt_state}
            pickle.dump(save_pytree, file)

    def load_model(self, args, epoch):
        """(params, opt_state) from checkpoints/Model_epoch<epoch>.hdf5 (FileNotFoundError if it is missing). The
        arrays are float64, and load as float64 because the main scripts set jax_enable_x64 (float32 without it)."""
        path = args['ckpt_dir']+'/Model_epoch{:d}.hdf5'.format(epoch)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} not found: check outFile_name, ExpData_name and epochstart")
        with open(path, 'rb') as file:
            data = pickle.load(file)
        print('loaded model parameters of epoch {:d}'.format(epoch))
        return data["params"], data["opt_state"]
