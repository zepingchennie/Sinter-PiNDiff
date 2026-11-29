"""Supplementary Table S8: diverged and non-converged ensemble members, from the stored training-loss histories
(checkpoints/TrainLoss_pytree.hdf5, epochs x members) of every run that the manuscript uses, read from <runs> =
trained_models/ or $SINTER_RUNS (see runs_root.py).

Per member (the same thresholds for every run family):
  diverged       the training loss became non-finite at some epoch
  not converged  final training loss > OUTLIER x the median final training loss of its ensemble and > FLOOR.
                 The loss is a sum over training conditions of relative mean squared errors (density, grain size), so
                 below FLOOR = 0.01 every condition is fitted within a root-mean-square relative error of 10 %; the
                 floor keeps members that differ only between near-exact fits unflagged.

Run families (folders under <runs>; 83 runs, each must have finished all its epochs):
  table4     the models of the model comparison (output_<Model>_table4/<mat>; Classical = 5 starts)   12 runs
  folds      leave-one-condition-out fold runs at 1000 epochs (output_<Model>_cv_lr1e-3_e1000/<mat>_ho-<case>)  54
  ablation   density ablations, seed 600 (output_PiNDiff_ablation/noRho*_s600_*; the full model is the table4 run)  9
  g0         initial-grain-size sensitivity (output_PiNDiff_G0sens; the reference G0 is the table4 run)   8

Prints a summary per run family, model and material, and for each flagged member the final and median training loss,
their ratio, and the lowest training loss and its epoch.

usage: python analysis/training_health.py
"""
import glob
import os
import pickle

os.environ.setdefault("JAX_PLATFORMS", "cpu")   # the loss pickles hold JAX arrays; reading them needs no GPU

import numpy as np

from runs_root import RUNS_ROOT

OUTLIER, FLOOR = 5.0, 0.01
MODELS = ['PiNDiff', 'MLP', 'ResNet', 'Classical']
NETWORKS = ['PiNDiff', 'MLP', 'ResNet']   # the classical fit has no fold runs
MATERIALS = ('Gupta', 'Han', 'Laha')
N_RUNS = {'table4': 12, 'folds': 54, 'ablation': 9, 'g0': 8}
NEPOCH = {'Classical': 5000}   # training epochs per model; 1000 for the networks


def material(name):
    for mat in MATERIALS:
        if mat in name:
            return mat
    raise ValueError(f'no material in run name {name}')


def families():
    """(family, model, run folder) of every run, in the order of the summary."""
    runs = []
    for m in MODELS:
        runs += [('table4', m, d) for d in sorted(glob.glob(os.path.join(RUNS_ROOT, f'output_{m}_table4', '*')))]
    for m in NETWORKS:
        runs += [('folds', m, d)
                 for d in sorted(glob.glob(os.path.join(RUNS_ROOT, f'output_{m}_cv_lr1e-3_e1000', '*')))]
    runs += [('ablation', 'PiNDiff', d)
             for d in sorted(glob.glob(os.path.join(RUNS_ROOT, 'output_PiNDiff_ablation', 'noRho*_s600_*')))]
    runs += [('g0', 'PiNDiff', d) for d in sorted(glob.glob(os.path.join(RUNS_ROOT, 'output_PiNDiff_G0sens', '*')))]
    for fam, n in N_RUNS.items():
        found = sum(f == fam for f, _, _ in runs)
        if found != n:
            raise FileNotFoundError(f'{fam}: {found} runs under {RUNS_ROOT}, expected {n}')
    return runs


def check(loss):
    """Per-member flags and statistics of one (epochs, members) training-loss history."""
    L = np.asarray(loss, dtype=float)
    finite = np.isfinite(L)
    diverged = ~finite.all(axis=0)
    Lf = np.where(finite, L, np.inf)
    final, best = L[-1], Lf.min(axis=0)
    med = np.median(final[~diverged]) if (~diverged).any() else np.nan
    ratio_med = np.where(diverged, np.inf, final / med)
    return dict(members=L.shape[1], final=final, best=best, best_epoch=Lf.argmin(axis=0) + 1, median=med,
                diverged=diverged, not_converged=~diverged & (ratio_med > OUTLIER) & (final > FLOOR),
                ratio_med=ratio_med)


def main():
    runs, members = [], []
    for fam, model, d in families():
        p = os.path.join(d, 'checkpoints', 'TrainLoss_pytree.hdf5')
        if not os.path.exists(p):
            raise FileNotFoundError(f'{p} not found')
        with open(p, 'rb') as f:
            L = np.asarray(pickle.load(f), dtype=float)
        run = os.path.relpath(d, RUNS_ROOT)
        if len(L) != NEPOCH.get(model, 1000):
            raise ValueError(f'{run}: training loss of {len(L)} epochs, expected {NEPOCH.get(model, 1000)} '
                             '(unfinished run?)')
        r = check(L)
        runs.append(dict(family=fam, model=model, material=material(run), run=run, members=r['members'],
                         n_diverged=int(r['diverged'].sum()), n_not_converged=int(r['not_converged'].sum()),
                         median_final=f"{r['median']:.4g}"))
        for j in range(r['members']):
            members.append(dict(run=run, member=j + 1, final=f"{r['final'][j]:.4g}", lowest=f"{r['best'][j]:.4g}",
                                lowest_epoch=int(r['best_epoch'][j]), final_over_median=f"{r['ratio_med'][j]:.3g}",
                                flagged=bool(r['diverged'][j] or r['not_converged'][j])))

    print(f'not converged: final training loss > {OUTLIER:g} x ensemble median and > {FLOOR:g}')
    print(f"{'family':10s} {'model':9s} {'mat':6s} {'runs':>4s} {'members':>7s} {'diverged':>8s} {'not conv.':>9s}")
    for fam in dict.fromkeys(r['family'] for r in runs):
        for model in MODELS:
            for mat in MATERIALS:
                rr = [r for r in runs if (r['family'], r['model'], r['material']) == (fam, model, mat)]
                if rr:
                    print(f"{fam:10s} {model:9s} {mat:6s} {len(rr):4d} {sum(r['members'] for r in rr):7d} "
                          f"{sum(r['n_diverged'] for r in rr):8d} {sum(r['n_not_converged'] for r in rr):9d}")
    for fam in dict.fromkeys(r['family'] for r in runs):
        rr = [r for r in runs if r['family'] == fam]
        print(f"total {fam:9s}: {len(rr)} runs, {sum(r['members'] for r in rr)} members, "
              f"diverged {sum(r['n_diverged'] for r in rr)}, not converged {sum(r['n_not_converged'] for r in rr)}")
    median_final = {r['run']: r['median_final'] for r in runs}
    print('\nflagged members (final / ensemble median; lowest training loss and its epoch):')
    for m in members:
        if m['flagged']:
            print(f"  {m['run']:55s} member {m['member']}: final {m['final']:>9s} median "
                  f"{median_final[m['run']]:>9s} (x{m['final_over_median']}), "
                  f"lowest {m['lowest']} @ {m['lowest_epoch']}")


if __name__ == '__main__':
    main()
