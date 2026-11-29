"""Supplementary Fig. S1 and Table S7: training and validation (held-out) loss in leave-one-condition-out
cross-validation.

Reads checkpoints/TrackLoss_pytree.hdf5 (loss of every condition, every 10 epochs, written by solver/tracking.py) of
the fold runs <runs>/output_<Model>_cv_lr1e-3_e1000/<mat>_ho-<case>/ (scripts/run_cv_folds.sh <Model>; <runs> =
trained_models/ or $SINTER_RUNS, see runs_root.py), trained at the settings of the model comparison; each fold trains
on all training conditions but one, so a material has one fold per training condition. Per fold run, over all members:
  * training loss   = per-condition loss (normalized MSE, density + grain, the training objective) averaged over the
                      conditions the fold trained on, then over the members
  * validation loss = the same loss of the held-out condition, averaged over the members
Over folds: geometric mean (+- 1 SE in log space). Every fold run must be finished, i.e. its TrackLoss must reach
epoch 1000 (TrackLoss is also written every save_model_epoch during training).

Prints Table S7, per model x material: validation loss at initialization, its lowest value after epoch 0 (and epoch),
at epoch 500 and 1000; ratios; folds whose validation loss rose over the second half of training (epoch-1000 value >
RISE x epoch-500 value); training loss at epoch 1000. Then, per panel of Fig. S1: final and lowest validation loss
and max/min over the members of their final validation loss.
Writes Fig. S1 -> paper_plot/cv_curves.png: one row per model, one column per material, each column sharing its
y-axis; thin lines: each member's validation loss, averaged over the folds in the same way.

usage: python analysis/cv_folds.py      (no JAX needed)
"""
import glob
import os
import pickle
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style as S   # noqa: E402  (shared figure style)
from runs_root import RUNS_ROOT   # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODELS = ['PiNDiff', 'MLP', 'ResNet']
MATERIALS = ['Gupta', 'Han', 'Laha']
TITLES = {'Gupta': 'MgO', 'Han': 'Al-doped ZnO', 'Laha': 'CaO-doped ThO$_2$'}
NAMES = {'PiNDiff': 'Sinter-PiNDiff', 'MLP': 'MLP', 'ResNet': 'ResNet'}
RUN_DIR = {m: os.path.join(RUNS_ROOT, f'output_{m}_cv_lr1e-3_e1000') for m in MODELS}
N_FOLDS = {'Gupta': 3, 'Han': 9, 'Laha': 6}   # one fold per training condition
NEPOCH = 1000
BLUE, ORANGE = '#2a78d6', '#eb6834'   # validation, training
PNG = os.path.join(ROOT, 'paper_plot', 'cv_curves.png')
RISE = 1.1          # a fold's validation loss "rose" if its epoch-1000 value exceeds RISE x its epoch-500 value


def _inf(x):
    """Array copy with non-finite entries set to +inf."""
    x = np.array(x, dtype=float)
    x[~np.isfinite(x)] = np.inf
    return x


def load_fold(run_dir):
    """TrackLoss of one fold run and its held-out case."""
    with open(os.path.join(run_dir, 'checkpoints', 'TrackLoss_pytree.hdf5'), 'rb') as f:
        T = pickle.load(f)
    assert len(T['holdout']) == 1, f'{run_dir}: expected one held-out case, got {T["holdout"]}'
    return T, T['holdout'][0]


def member_curves(T, case):
    """(E, M) per-member training loss (mean over the trained cases) and validation loss; non-finite -> +inf."""
    err = _inf(T['err_rho'] + T['err_grain'])
    idx = [T['cases'].index(c) for c in T['trained_on']]
    return err[:, :, idx].mean(axis=2), err[:, :, T['cases'].index(case)]


def fold_mean(Y):
    """Geometric mean over folds (axis 0) and its +-1 SE band in log space."""
    K = Y.shape[0]
    lY = np.log(Y)
    m, se = lY.mean(axis=0), lY.std(axis=0, ddof=1) / np.sqrt(K)
    return np.exp(m), np.exp(m - se), np.exp(m + se)


def load_fold_curves(model):
    """{material: curves} of one model's finished fold runs: epochs, held-out cases, and the training and validation
    loss per fold and epoch, averaged over the members ('train', 'val') and per member ('train_m', 'val_m')."""
    assert os.path.isdir(RUN_DIR[model]), f'{RUN_DIR[model]} not found'
    curves = {}
    for mat in MATERIALS:
        all_runs = sorted(glob.glob(os.path.join(RUN_DIR[model], f'{mat}_ho-*')))
        if len(all_runs) != N_FOLDS[mat]:
            raise FileNotFoundError(f'{NAMES[model]} {mat}: {len(all_runs)} fold runs in {RUN_DIR[model]}, '
                                    f'expected {N_FOLDS[mat]}')
        missing = [d for d in all_runs if not os.path.exists(os.path.join(d, 'checkpoints', 'TrackLoss_pytree.hdf5'))]
        if missing:
            raise FileNotFoundError(f'{NAMES[model]} {mat}: no checkpoints/TrackLoss_pytree.hdf5 in {missing}')
        done = {d: load_fold(d) for d in all_runs}
        unfinished = {os.path.basename(d): int(v[0]['epoch'][-1]) for d, v in done.items()
                      if v[0]['epoch'][-1] != NEPOCH}
        if unfinished:
            raise ValueError(f'{NAMES[model]} {mat}: fold runs not finished (last tracked epoch, expected {NEPOCH}): '
                             f'{unfinished}')
        per = {case: (np.asarray(T['epoch']), *member_curves(T, case)) for T, case in done.values()}
        assert len({tuple(e) for e, _, _ in per.values()}) == 1, f'{model} {mat}: folds tracked at different epochs'
        assert len({v.shape[1] for _, _, v in per.values()}) == 1, f'{model} {mat}: folds with different member counts'
        c = dict(epoch=next(iter(per.values()))[0], cases=list(per),
                 train_m=np.array([t for _, t, _ in per.values()]),          # (folds, epochs, members)
                 val_m=np.array([v for _, _, v in per.values()]))
        c['train'], c['val'] = c['train_m'].mean(axis=2), c['val_m'].mean(axis=2)
        c['n_members'] = c['val_m'].shape[2]
        curves[mat] = c
    return curves


def table(curves):
    """Table S7."""
    rows = []
    for model in MODELS:
        for mat in MATERIALS:
            c = curves[model][mat]
            ep, V = c['epoch'], c['val']                                     # V: (folds, epochs)
            member_final = fold_mean(c['val_m'][:, -1, :])[0]                # (members,): fold mean per member
            mv = fold_mean(V)[0]
            i500, i1000 = int(np.where(ep == 500)[0][0]), int(np.where(ep == NEPOCH)[0][0])
            k = 1 + int(np.argmin(mv[1:]))                                   # lowest after epoch 0
            rose = [case for case, v in zip(c['cases'], V) if v[i1000] > RISE * v[i500]]
            rows.append(dict(model=model, material=mat, folds=len(V), val_epoch0=mv[0], val_lowest_after0=mv[k],
                             epoch_lowest_after0=int(ep[k]), val_epoch500=mv[i500], val_final=mv[i1000],
                             final_over_lowest_after0=mv[i1000] / mv[k], final_over_epoch0=mv[i1000] / mv[0],
                             final_over_epoch500=mv[i1000] / mv[i500], train_final=fold_mean(c['train'])[0][i1000],
                             fold_final_min=V[:, i1000].min(), fold_final_max=V[:, i1000].max(),
                             member_final_max_over_min=member_final.max() / member_final.min(),
                             folds_rising_2nd_half=len(rose), rising_folds=' '.join(rose)))

    print('validation loss (geometric mean over folds)')
    for r in rows:
        print(f"  {r['model']:8s} {r['material']:5s} {r['folds']} folds | epoch 0 {r['val_epoch0']:.4f}  lowest "
              f"after 0 {r['val_lowest_after0']:.4f} @ {r['epoch_lowest_after0']:4d}  @500 "
              f"{r['val_epoch500']:.4f}  @1000 {r['val_final']:.4f}  final/lowest "
              f"{r['final_over_lowest_after0']:.2f}  final/epoch0 {r['final_over_epoch0']:.2f}  final/@500 "
              f"{r['final_over_epoch500']:.2f}  folds {r['fold_final_min']:.2g}-{r['fold_final_max']:.2g}  members "
              f"max/min {r['member_final_max_over_min']:.1f}  training loss @1000 {r['train_final']:.2e}  rising folds "
              f"{r['folds_rising_2nd_half']} {r['rising_folds']}")


def panel_summary(curves):
    """Per panel of Fig. S1: final training and validation loss, lowest validation loss and its epoch, and the spread
    over the members of the final validation loss."""
    for model in MODELS:
        for mat, c in curves[model].items():
            mv = fold_mean(c['val'])[0]
            i_min = int(np.argmin(mv))
            final_m = np.array([fold_mean(c['val_m'][:, :, m])[0][-1] for m in range(c['n_members'])])
            print(f"{NAMES[model]:14s} {mat:5s}: {len(c['cases'])} folds x {c['n_members']} members | epoch "
                  f"{c['epoch'][-1]}: train {fold_mean(c['train'])[0][-1]:.3e}, validation {mv[-1]:.3e}; lowest "
                  f"validation {mv[i_min]:.3e} at epoch {c['epoch'][i_min]} (final/lowest {mv[-1] / mv[i_min]:.2f}); "
                  f"members' final validation max/min {final_m.max() / final_m.min():.1f}")


def figure(curves):
    """Fig. S1."""
    nr = len(MODELS)
    S.apply()
    fig, axes = plt.subplots(nr, len(MATERIALS), figsize=(S.WIDTH, 3.6 * nr), squeeze=False, sharex=True,
                             sharey='col', gridspec_kw={'hspace': 0.12, 'wspace': 0.24})
    for r, model in enumerate(MODELS):
        for j, mat in enumerate(MATERIALS):
            ax = axes[r, j]
            if r == 0:
                ax.set_title(TITLES[mat])
            if r == nr - 1 and j == len(MATERIALS) // 2:
                ax.set_xlabel('Epoch')
            if j == 0:
                ax.set_ylabel(f'{NAMES[model]}\nper-condition loss')
            c = curves[model][mat]
            for m in range(c['n_members']):
                ax.plot(c['epoch'], fold_mean(c['val_m'][:, :, m])[0], color=BLUE, lw=0.9, alpha=0.5, zorder=1)
            for key, color in [('train', ORANGE), ('val', BLUE)]:
                m, lo, hi = fold_mean(c[key])
                ax.fill_between(c['epoch'], lo, hi, color=color, alpha=0.15, lw=0, zorder=0)
                ax.plot(c['epoch'], m, color=color, lw=2.2, zorder=2)
            ax.set_yscale('log')
            ax.text(0.97, 0.95, f"{len(c['cases'])} folds, {c['n_members']} members", transform=ax.transAxes,
                    ha='right', va='top', fontsize=S.TICK)
    handles = [Line2D([], [], color=ORANGE, lw=2.2), Line2D([], [], color=BLUE, lw=2.2),
               Line2D([], [], color=BLUE, lw=0.9, alpha=0.6)]
    labels = ['Training (geometric mean of folds $\\pm$ SE)',
              'Validation, held-out condition (geometric mean of folds $\\pm$ SE)',
              'Validation, single initialization (geometric mean of folds)']
    fig.legend(handles, labels, loc='upper center', ncol=1, bbox_to_anchor=(0.5, -0.005), **S.LEGEND_KW)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.96, bottom=0.07)
    os.makedirs(os.path.dirname(PNG), exist_ok=True)
    fig.savefig(PNG, bbox_inches='tight')
    plt.close(fig)
    print('wrote', PNG)


def main():
    curves = {model: load_fold_curves(model) for model in MODELS}
    table(curves)
    panel_summary(curves)
    figure(curves)


if __name__ == '__main__':
    main()
