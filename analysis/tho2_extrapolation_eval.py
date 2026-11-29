"""Supplementary Table S5: composition extrapolation to 8.8 mol% CaO in CaO-doped ThO2.

1. Data (input/Exp_data_Laha/case_comb_inter1315160p4p.pkl): relative density at the end of the 120-min hold for each
   composition and temperature, the largest density in the training conditions, and the number of 8.8 mol%
   observations above it.
2. Runs (checkpoints/{Datamt_test_epoch<N>_pytree,data_test}.hdf5, latest N): Table 4 metrics
   (analysis/plot_model_comparison.condition_errors, ensemble-mean prediction, mean of e_c over the conditions) on
   groups of ThO2 conditions, and the signed density bias at 8.8 mol% (ensemble mean minus measurement, percentage
   points, mean over the observations at t > 0) at 1300-1400 and 1500-1600 C, for
     - the four Table 4 models (RUNS of analysis/plot_model_comparison.py),
     - Sinter-PiNDiff retrained at other initial grain sizes (<runs>/output_PiNDiff_G0sens/Laha_G0-<um>um,
       <runs> = trained_models/ or $SINTER_RUNS, see runs_root.py).
   Every condition of the groups is a test condition of every run (checked).

Prints both (errors +- member sd).
usage: python analysis/tho2_extrapolation_eval.py
"""
import os
import pickle
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")   # the rollout pickles hold JAX arrays; reading them needs no GPU

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_model_comparison as MC   # noqa: E402  (Table 4 metric definitions and runs)

DATA = os.path.join(MC.ROOT, "input", "Exp_data_Laha", "case_comb_inter1315160p4p.pkl")
TEMPS = (1300, 1400, 1500, 1550, 1600)
COMPS = ("0p00", "2p31", "4p25", "8p80")   # CaO mol% as written in the condition names
GROUPS = {   # name: conditions
    "x8p80": [f"case_8p80CaO_{T}" for T in TEMPS],                                          # composition extrapolation
    "x2p31": [f"case_2p31CaO_{T}" for T in TEMPS],                                          # composition interpolation
    "T_interp": [f"case_{x}CaO_{T}" for x in ("0p00", "4p25") for T in (1400, 1550)],       # temperature interpolation
    "fixed_1550": [f"case_{x}CaO_1550" for x in ("0p00", "2p31", "4p25")],                  # interpolation at 1550 C
}
GROUP_ERRORS = [("E_rho", "x8p80"), ("E_rho", "x2p31"), ("E_rho", "T_interp"), ("E_rho", "fixed_1550"),
                ("E_g", "x8p80")]   # (Table 4 column, group) pairs printed
BIAS = {"bias_8p80_1300_1400": [f"case_8p80CaO_{T}" for T in (1300, 1400)],
        "bias_8p80_1500_1600": [f"case_8p80CaO_{T}" for T in (1500, 1550, 1600)]}
RUNS = [(m, MC.RUNS[m]["Laha"]) for m in ("MLP", "ResNet", "Classical", "PiNDiff")] + [
    ("PiNDiff, G0 = 0.5 um", "output_PiNDiff_G0sens/Laha_G0-0.5um"),
    ("PiNDiff, G0 = 1.0 um", "output_PiNDiff_G0sens/Laha_G0-1.0um"),
]


def end_of_hold_density():
    """Per temperature: density [%] at the end of the hold for each composition and the differences between
    compositions; the number of 8.8 mol% observations (t > 0) above the largest training density. Also returns that
    largest training density [%]."""
    with open(DATA, "rb") as f:
        d = pickle.load(f)
    rho = {c: np.asarray(d[c]["rho"], dtype=float).ravel() for c in list(d["cases_train"]) + list(d["cases_test"])}
    rho_max = max(rho[c].max() for c in d["cases_train"])
    rows = []
    for T in TEMPS:
        end = {x: 100 * rho[f"case_{x}CaO_{T}"][-1] for x in COMPS}
        rows.append(dict(T_C=T, **{f"rho_120min_{x}": end[x] for x in COMPS},
                         d_8p80_minus_4p25=end["8p80"] - end["4p25"], d_4p25_minus_0p00=end["4p25"] - end["0p00"],
                         n_8p80_obs_above_training_max=int(np.sum(rho[f"case_8p80CaO_{T}"][1:] > rho_max))))
    return rows, 100 * rho_max


def group_error(err, column, conds):
    """Mean of e_c over the conditions of a group that have the column's quantity: (ensemble-mean prediction, sd over
    the members of the per-member value)."""
    have = [c for c in conds if c in err[column]]
    e = np.array([err[column][c] for c in have])   # conditions x (members + 1)
    return float(e[:, -1].mean()), float(np.std(e[:, :-1].mean(axis=0), ddof=1))


def run_row(name, run):
    """Group errors and 8.8 mol% density biases of one run."""
    epoch = MC.run_epoch(run)
    ens, ex = MC.load_rollout(run, epoch), MC.load_data(run)
    cases = sorted({c for g in GROUPS.values() for c in g})
    assert set(cases) <= set(ex["cases_test"]), (run, sorted(set(cases) - set(ex["cases_test"])))
    err = MC.condition_errors(ens, ex, cases)
    row = dict(run=name)
    for column, group in GROUP_ERRORS:
        row[f"{column}_{group}"], row[f"{column}_{group}_member_sd"] = group_error(err, column, GROUPS[group])
    for key, conds in BIAS.items():
        b = []
        for c in conds:
            obs, pred = MC.extract_predictions(ens, ex, c, "density")
            b.append(100 * (pred.mean(axis=0) - obs))
        row[key] = float(np.mean(np.concatenate(b)))
    return row


def main():
    drows, rho_max = end_of_hold_density()
    print(f"largest training density: {rho_max:.1f} %")
    for r in drows:
        print(f"  {r['T_C']} C  rho(120 min) " + " ".join(f"{x}: {r[f'rho_120min_{x}']:.1f}" for x in COMPS)
              + f" | 8.8-4.25 {r['d_8p80_minus_4p25']:+.1f} | 4.25-0 {r['d_4p25_minus_0p00']:+.1f}"
              + f" | 8.8 obs above training max {r['n_8p80_obs_above_training_max']}")

    for name, run in RUNS:
        r = run_row(name, run)

        def pm(k):
            return f"{r[k]:5.2f} +- {r[k + '_member_sd']:5.2f}"

        print(f"{r['run']:26s} | E_rho 8.8 {pm('E_rho_x8p80')}"
              f"  2.31 {r['E_rho_x2p31']:5.2f}  T-interp {r['E_rho_T_interp']:5.2f}  1550 set {pm('E_rho_fixed_1550')}"
              f" | E_g 8.8 {pm('E_g_x8p80')} | bias 8.8"
              f" 1300-1400 {r['bias_8p80_1300_1400']:+5.2f}  1500-1600 {r['bias_8p80_1500_1600']:+5.2f}")


if __name__ == "__main__":
    main()
