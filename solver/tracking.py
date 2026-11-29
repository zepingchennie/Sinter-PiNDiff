"""Evaluation of extra cases during training (e.g. held-out cross-validation cases).

With `track_pkl_name` set (e.g. the training pickle, which still includes the cv_holdout case, or the material's
case_comb pickle), every `track_every` epochs (and at the start epoch, before any update) every ensemble member is
rolled out on every case of that pickle and scored, case by case, with the training loss itself
(solver/labels.py::err_with_observables). Used by all trainers (Sinter-PiNDiff, Classical fit, MLP, ResNet).
Epoch N means the parameters after N updates, as in Model_epoch<N>.hdf5.

checkpoints/TrackLoss_pytree.hdf5 (a pickle of numpy arrays):
    epoch       (E,)               evaluated epochs
    err_rho     (E, M, C)          per-case normalized MSE of density (the training loss term)
    err_grain   (E, M, C)          per-case normalized MSE of grain size (0 where the case has no grain data)
    rho_pred    {case: (E, M, n)}  density at the density observation times (same interpolation as the loss)
    grain_pred  {case: (E, M, n)}  grain size at the grain observation times
    rho_obs, grain_obs {case: (n, 5)}  observation rows [t, value, w1, w2, i] (solver/labels.py)
    cases (C,), cases_train / cases_test (split in the pickle), trained_on (cases actually trained on),
    holdout (cv_holdout cases)
"""
import os
import pickle

import jax
import jax.numpy as jnp
import numpy as np

from solver.labels import cv_holdout, label_data_n_loss
from utils.utils import PyTree


def _at_obs(traj, obs):
    """Simulated trajectory (T,) at the observation rows [t, value, w1, w2, i], as in err_with_observables."""
    idx = obs[:, 4].astype(int)
    return obs[:, 2] * traj[idx] + obs[:, 3] * traj[idx + 1]


class Tracker:
    """Scores every member on the cases of args['track_pkl_name'] during training (see the module docstring)."""

    @classmethod
    def create(cls, trainer, args, argsn, params):
        """A Tracker if args['track_pkl_name'] is set, else None."""
        return cls(trainer, args, argsn, params) if args.get('track_pkl_name') else None

    def __init__(self, trainer, args, argsn, params):
        self.every = int(args['track_every'])
        self.path = os.path.join(args['ckpt_dir'], 'TrackLoss_pytree.hdf5')

        # test-mode load of the tracking pickle: no holdout, and it is saved as data_test.hdf5, not data_train
        labels = label_data_n_loss({**args, 'pkl_name': args['track_pkl_name'], 'train_model': False})
        data = labels.load_data()
        self.cases = list(data['case_list'])
        idxs = jnp.arange(len(self.cases))
        icbc = trainer.extract_ICBC(trainer.get_IC_BC(argsn, Data_exp=data), idxs)
        exp = trainer.extract_exp(data, idxs)

        self.meta = dict(
            cases=self.cases,
            cases_train=list(data.get('cases_train', [])),
            cases_test=list(data.get('cases_test', [])),
            trained_on=list(trainer.load_data()['case_list']),
            holdout=cv_holdout(args),
            rho_obs={c: np.asarray(exp[i]['rho_t']) for i, c in enumerate(self.cases)},
            grain_obs={c: np.asarray(exp[i]['grain_t']) for i, c in enumerate(self.cases) if 'grain_t' in exp[i]},
        )

        def evaluate(p):
            Datat = trainer.multi_sintering_scan(p, dict(icbc))   # the scan writes top-level keys (C0, D_rho, k_g) of its input
            err_rho, err_grain, rho_pred, grain_pred = [], [], {}, {}
            for i, case in enumerate(self.cases):
                one = {'gbl_density': Datat['gbl_density'][:, i:i+1], 'grain': Datat['grain'][:, i:i+1]}
                e = labels.err_with_observables(p, one, {0: exp[i]})
                err_rho.append(jnp.asarray(e['err_rho'], dtype=float))
                err_grain.append(jnp.asarray(e['err_grain'], dtype=float))
                rho_pred[case] = _at_obs(Datat['gbl_density'][:, i], exp[i]['rho_t'])
                if 'grain_t' in exp[i]:
                    grain_M = jnp.mean(Datat['grain'][:, i], axis=(1, 2))
                    grain_pred[case] = _at_obs(grain_M, exp[i]['grain_t'])
            return dict(err_rho=jnp.stack(err_rho), err_grain=jnp.stack(err_grain),
                        rho_pred=rho_pred, grain_pred=grain_pred)

        self.fn = jax.jit(jax.vmap(evaluate, in_axes=(PyTree.set_val(params, val=0),)))
        self.records = []

        # groups for the printed summary; cases that are neither trained on, held out nor in cases_test are not
        # summarized (all cases are saved)
        role = {c: 'train' for c in self.meta['trained_on']}
        role.update({c: 'holdout' for c in self.meta['holdout']})
        self.groups = {g: [i for i, c in enumerate(self.cases) if role.get(c, 'test' if c in self.meta['cases_test'] else 'other') == g]
                       for g in ['train', 'holdout', 'test']}
        print(f"Tracking {len(self.cases)} cases of {args['track_pkl_name']} every {self.every} epochs: "
              + ', '.join(f'{g} {len(v)}' for g, v in self.groups.items()))

    def __call__(self, epoch, params):
        """Evaluate and record `epoch`; prints the member-mean loss of each group (train, holdout, test)."""
        r = jax.device_get(self.fn(params))
        r = jax.tree_util.tree_map(np.asarray, r)
        r['epoch'] = epoch
        self.records.append(r)
        tot = (r['err_rho'] + r['err_grain']).mean(axis=0)   # member mean, per case
        print(f"track {epoch} | " + ' '.join(f"{g} {tot[v].mean():.3e}" for g, v in self.groups.items() if v), flush=True)

    def step(self, epoch, params):
        """Evaluate every track_every epochs."""
        if epoch % self.every == 0:
            self(epoch, params)

    def finish(self, epoch, params):
        """Evaluate the final epoch (unless already done) and save."""
        if not self.records or self.records[-1]['epoch'] != epoch:
            self(epoch, params)
        self.save()

    def save(self):
        """Write checkpoints/TrackLoss_pytree.hdf5 (numpy arrays, so the dtype does not depend on jax_enable_x64)."""
        rec = self.records
        out = dict(self.meta, epoch=np.array([r['epoch'] for r in rec]),
                   err_rho=np.stack([r['err_rho'] for r in rec]),
                   err_grain=np.stack([r['err_grain'] for r in rec]),
                   rho_pred={c: np.stack([r['rho_pred'][c] for r in rec]) for c in rec[0]['rho_pred']},
                   grain_pred={c: np.stack([r['grain_pred'][c] for r in rec]) for c in rec[0]['grain_pred']})
        with open(self.path, 'wb') as f:
            pickle.dump(out, f)
