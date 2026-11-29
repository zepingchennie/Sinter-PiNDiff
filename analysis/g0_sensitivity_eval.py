"""Table 5 and Fig. 13: sensitivity of Sinter-PiNDiff to the assumed initial grain size G0 (runs:
scripts/run_g0_sensitivity.sh).

Reads the test-mode rollouts (checkpoints/{Datamt_test_epoch1000_pytree,data_test}.hdf5) and training-loss histories
(checkpoints/TrainLoss_pytree.hdf5) of Sinter-PiNDiff retrained at other G0 values,
<runs>/output_PiNDiff_G0sens/<mat>_G0-<um>um; the run at the reference G0 is the Table 4 run
<runs>/output_PiNDiff_table4/<mat> (<runs> = trained_models/ or $SINTER_RUNS, see runs_root.py). The MLP, ResNet and Classical runs of Table 4 (RUNS of
analysis/plot_model_comparison.py) give the best baseline value per metric, the margin the G0 spread is compared with.

Prints, per material and G0 value (Table 5):
  - final training loss (mean [min, max] over the 5 members),
  - the Table 4 metrics of the ensemble-mean prediction over the test conditions (+- member sd; compute_metrics of
    analysis/plot_model_comparison.py, so the definitions are identical to Table 4),
and per material the spread of each metric over G0, the best baseline value and the worst value over G0; then the
spread over G0 of the ensemble-mean prediction at the test observations (median; density pp, grain % of measured).

Writes Fig. 13 -> paper_plot/g0_sensitivity_rollouts_linear.png: ensemble-mean density and grain size vs time at the
Figs. 9-11 test condition, one line per G0, with the measurements.

usage: python analysis/g0_sensitivity_eval.py
"""
import os
import pickle
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")   # the rollout pickles hold JAX arrays; reading them needs no GPU

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_model_comparison as MC   # noqa: E402  (Table 4 metric definitions, RUNS, SYSTEMS)
import paper_style as S              # noqa: E402  (shared figure style)

FIG = os.path.join(MC.PAPER_PLOT_DIR, "g0_sensitivity_rollouts_linear.png")
EPOCH = 1000
SWEEP = "output_PiNDiff_G0sens"
G0_UM = {  # material: (reference G0 [um], G0 values run [um]), as in scripts/run_g0_sensitivity.sh
    "Gupta": (0.2, [0.1, 0.2, 0.4, 2.0]),
    "Han": (0.26, [0.13, 0.26, 0.52, 0.78]),
    "Laha": (2.0, [0.5, 1.0, 2.0]),
}
SYSTEM = {s["mat"]: s for s in MC.SYSTEMS}   # figure condition, title and condition label
METRICS = MC.COLUMNS
RAMP = {4: ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"], 3: ["#86b6ef", "#256abf", "#0d366b"]}   # light = smallest G0
INK = "#202020"


def run_dir(mat, g):
    """Run folder (under MC.RUNS_ROOT) at G0 = g um; the reference G0 is the Table 4 run."""
    if g == G0_UM[mat][0]:
        return MC.RUNS["PiNDiff"][mat]
    return f"{SWEEP}/{mat}_G0-{g}um"


def check_runs():
    """FileNotFoundError naming every G0 run without its epoch-EPOCH test-mode rollout."""
    missing = [os.path.join(MC.RUNS_ROOT, run_dir(mat, g)) for mat, (_, gs) in G0_UM.items() for g in gs
               if not os.path.exists(os.path.join(MC.RUNS_ROOT, run_dir(mat, g), "checkpoints",
                                                  f"Datamt_test_epoch{EPOCH}_pytree.hdf5"))]
    if missing:
        raise FileNotFoundError(f"no test-mode rollout Datamt_test_epoch{EPOCH}_pytree.hdf5 in: " + ", ".join(missing))


def train_loss(run):
    """Final training loss: mean, min and max over the members."""
    with open(os.path.join(MC.RUNS_ROOT, run, "checkpoints", "TrainLoss_pytree.hdf5"), "rb") as f:
        last = np.asarray(pickle.load(f))[-1]
    return float(np.mean(last)), float(np.min(last)), float(np.max(last))


def best_baseline(mat):
    """{metric: (lowest value, model)} over the MLP, ResNet and Classical runs of Table 4."""
    best = {}
    for model in ("MLP", "ResNet", "Classical"):
        run = MC.RUNS[model][mat]
        m = MC.compute_metrics(run, MC.run_epoch(run))
        for k in METRICS:
            if k not in best or m[k] < best[k][0]:
                best[k] = (m[k], model)
    return best


def spread_at_observations():
    """Per material: spread (max - min over the G0 values, reference included) of the ensemble-mean prediction at the
    test observations (t > 0); density in percentage points, grain size in % of the measured value. Median over all
    test observations and over the first observation of each test condition."""
    for mat, (_, gs) in G0_UM.items():
        runs = [run_dir(mat, g) for g in gs]
        ens = [MC.load_rollout(r, EPOCH) for r in runs]
        exs = [MC.load_data(r) for r in runs]
        for prop in ("density", "grain"):
            first, every = [], []
            for c in exs[0]["cases_test"]:
                preds = []
                for e, x in zip(ens, exs):
                    obs, pred = MC.extract_predictions(e, x, c, prop)
                    if len(obs) == 0:
                        break
                    preds.append(100 * pred.mean(axis=0) * (1.0 if prop == "density" else 1.0 / obs))
                if len(preds) < len(runs):
                    continue
                spread = np.ptp(np.array(preds), axis=0)
                first.append(spread[0])
                every.extend(spread)
            print(f"  {mat:5s} {prop:7s} spread over G0 at the {len(every)} test observations: median"
                  f" {np.median(every):.2f} (max {np.max(every):.2f}); first observation of each condition: median"
                  f" {np.median(first):.2f}  [{'pp' if prop == 'density' else '% of measured'}]")


def plot():
    """Fig. 13: time from t = 0 on a linear axis, with the measured initial density (identical in every run; the t = 0
    grain row is G0 itself and is not drawn)."""
    S.apply()
    fig, axes = plt.subplots(2, 3, figsize=(S.WIDTH, 9.0), gridspec_kw={"hspace": 0.42, "wspace": 0.2})
    for j, (mat, (gref, gs)) in enumerate(G0_UM.items()):
        results = [(g, MC.load_selected_case(run_dir(mat, g), EPOCH, SYSTEM[mat]["case"])) for g in gs]
        colors = RAMP.get(len(results), RAMP[4])
        ax_r, ax_g = axes[0, j], axes[1, j]
        for (g, res), c in zip(results, colors):
            ref = " (ref.)" if g == gref else ""
            lw = 3.0 if ref else 2.2
            ax_r.plot(res["time"], res["rho_mean"], color=c, lw=lw, label=f"$G_0$ = {g:g} $\\mu$m{ref}")
            ax_g.plot(res["time"], res["grain_mean"], color=c, lw=lw)
        if results:   # measurements (identical in every run except the t = 0 grain row, which is not drawn)
            obs = results[0][1]
            kg = obs["grain_t_exp"] > 0
            ax_r.plot(obs["rho_t_exp"], obs["rho_exp"], "o", ms=7, mfc="white", mec=INK, mew=1.5,
                      label="Measured", zorder=5)
            ax_g.plot(obs["grain_t_exp"][kg], obs["grain_exp"][kg], "o", ms=7, mfc="white", mec=INK, mew=1.5, zorder=5)
        ax_r.set_title(f"{SYSTEM[mat]['dataset_name']}\n{SYSTEM[mat]['condition']}")
        ax_r.legend(loc="lower right", handlelength=1.6, labelspacing=0.3, borderpad=0.4, **S.LEGEND_KW)
        if j == 0:
            ax_r.set_ylabel(S.DENSITY_LABEL)
            ax_g.set_ylabel(S.GRAIN_LABEL)
        if j == 1:
            for ax in (ax_r, ax_g):
                ax.set_xlabel(S.TIME_LABEL)
        if results:   # each row spans its own measurements, as in Figs. 9-11
            for ax, t_obs in ((ax_r, "rho_t_exp"), (ax_g, "grain_t_exp")):
                t_end = 1.06 * obs[t_obs].max()
                ax.set_xlim(-0.035 * t_end, t_end)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.91, bottom=0.08)
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG, bbox_inches="tight")
    plt.close(fig)


def main():
    check_runs()
    for mat, (gref, gs) in G0_UM.items():
        print(f"\n=== {mat}  (reference G0 = {gref} um)")
        best = best_baseline(mat)
        sweep = []   # Table 4 metrics of each G0 run
        for g in gs:
            run = run_dir(mat, g)
            m = MC.compute_metrics(run, EPOCH)
            lm, lmin, lmax = train_loss(run)
            sweep.append(m)
            role = "reference" if g == gref else "variant"
            print(f"  G0 {g:5.2f} um  {role:11s} train {lm:.4f} [{lmin:.4f}, {lmax:.4f}]  "
                  + "  ".join(f"{k} {m[k]:6.2f} +- {m[f'{k}_member_sd']:.2f}" for k in METRICS))
        if sweep:
            print("  spread over G0 (max - min) | best baseline | PiNDiff worst over G0")
            for k in METRICS:
                v = [m[k] for m in sweep]
                print(f"    {k:10s} {max(v) - min(v):6.2f} | {best[k][0]:6.2f} ({best[k][1]}) | {max(v):6.2f}")
            print("    min - max over G0: " + "  ".join(
                f"{k} {min(m[k] for m in sweep):.2f}-{max(m[k] for m in sweep):.2f}" for k in METRICS))

    print("\nspread of the predictions over G0")
    spread_at_observations()
    plot()
    print(f"\nwrote {FIG}")


if __name__ == "__main__":
    main()
