"""Fig. 12 and Supplementary Table S6: density-input ablations of Sinter-PiNDiff (runs: scripts/run_ablation.sh).

Arms (2 x 2, Table 4 protocol, seed 600; x = dopant mol% for ZnO/ThO2 only):
  full     D(T, rho, x), k(T, rho, x)      = the Table 4 model
  noRhoK   D(T, rho, x), k(T, x)           YAML rho_in_k: False
  noRhoD   D(T, x),      k(T, rho, x)      YAML rho_in_D: False
  noRhoDK  D(T, x),      k(T, x)           both
Reads checkpoints/{Datamt_test_epoch1000_pytree,data_test,TrainLoss_pytree}.hdf5 of the runs
<runs>/output_PiNDiff_ablation/<arm>_s600_<mat>, except the full model, which is the Table 4 run
<runs>/output_PiNDiff_table4/<mat> (<runs> = trained_models/ or $SINTER_RUNS, see runs_root.py). All five members
are kept.

Effect size of an ablation: for each member, the ratio of the Table 4 metric of that member's own prediction, ablated /
full (member i of both arms starts from the same initial weights for the unchanged network, so the ratios are paired);
reported as the mean of the five ratios +- their sample standard deviation (ddof 1, as the +- of Table 4).
Ratio < 1: the ablation is better.

Writes Fig. 12 -> paper_plot/ablation_figure.png. Columns: the three material systems. Rows 1-2: density and grain size
at the Figs. 9-11 test condition (SYSTEMS 'case' of analysis/plot_model_comparison.py), ensemble-mean prediction of
each arm, with the measurements; row 3: the effect sizes on the four Table 4 columns (point = mean, bar = +- sd).

Prints:
  - per arm: Table 4 metrics (compute_metrics of analysis/plot_model_comparison.py: mean over the test conditions of the
    per-condition relative error e_c of the ensemble-mean prediction, +- member sd); training fit (final training loss,
    density RMSE [pp] and grain RMSE [%] on the training conditions);
  - per arm: learned temperature dependence of k and D (log10 change between the coldest and hottest training
    temperature at a fixed density, from the test-mode rollouts; for noRhoK / noRhoDK this is the whole T effect of k)
    and change of k during the hold at the Figs. 9-11 test condition (end of hold / first grain-size observation);
  - the effect sizes (Supplementary Table S6);
  - per test condition and arm: e_c of the four Table 4 columns, ensemble-mean density RMSE / bias / final-time error
    [pp] and grain RMSE / bias / final-time error [%].

usage: python analysis/ablation.py
"""
import os
import pickle
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")   # the rollout pickles hold JAX arrays; reading them needs no GPU

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_model_comparison as MC   # noqa: E402  (Table 4 metric definitions, figure conditions, rollout loading)
import paper_style as S              # noqa: E402  (shared figure style)

PNG = os.path.join(MC.PAPER_PLOT_DIR, "ablation_figure.png")
RUN_DIR = "output_PiNDiff_ablation"
SEED = 600   # seed of the five members, as in the Table 4 runs
EPOCH = 1000
MATS = [("Gupta", "MgO"), ("Han", "ZnO"), ("Laha", "ThO2")]   # material, label in the printed output
SYSTEM = {s["mat"]: s for s in MC.SYSTEMS}                    # figure condition, title and condition label
ARMS = ["full", "noRhoK", "noRhoD", "noRhoDK"]
ABLATIONS = ARMS[1:]
ARM_LABEL = {"full": "full model (ρ in D and k)", "noRhoK": "ρ removed from k", "noRhoD": "ρ removed from D",
             "noRhoDK": "ρ removed from both"}
METRICS = MC.COLUMNS
TPAIRS = {   # (coldest, hottest) training condition of one composition, densities passed by both rollouts
    "Gupta": [("case_MgO_1450", "case_MgO_1650", [0.70, 0.80])],
    "Han": [("case_0p00Al_1100", "case_0p00Al_1400", [0.75, 0.90]), ("case_1p20Al_1100", "case_1p20Al_1400", [0.70])],
    "Laha": [("case_0p00CaO_1300", "case_0p00CaO_1600", [0.68, 0.72]), ("case_4p25CaO_1300", "case_4p25CaO_1600", [0.70])],
}
COLORS = dict(zip(ABLATIONS, ["#2a78d6", "#eb6834", "#1baf7a"]))   # line colors of the three ablations in Fig. 12
FULL_COLOR = "#0b0b0b"


def rel(arm, mat):
    """Run folder (under MC.RUNS_ROOT) of one arm; the full model is the Table 4 run."""
    if arm == "full":
        return MC.RUNS["PiNDiff"][mat]
    return f"{RUN_DIR}/{arm}_s{SEED}_{mat}"


def final_training_loss(run):
    """Training loss of each member at the last epoch (checkpoints/TrainLoss_pytree.hdf5, epochs x members)."""
    with open(os.path.join(MC.RUNS_ROOT, run, "checkpoints", "TrainLoss_pytree.hdf5"), "rb") as f:
        return np.asarray(pickle.load(f))[-1]


def per_case(ens, exp, cases):
    """Per condition (t > 0 observations): e_c of the Table 4 columns for the ensemble-mean prediction (key <column>)
    and for each member's own prediction (key <column>_members); ensemble-mean density RMSE / bias / final-time error
    [pp] with the sum of squared errors and the number of observations (sse_r, n_r), and grain RMSE / bias / final-time
    error [%] with the number of observations (n_g)."""
    errors = MC.condition_errors(ens, exp, cases)
    out = {}
    for c in cases:
        d = {k: float(errors[k][c][-1]) for k in METRICS if c in errors[k]}
        d.update({k + "_members": np.asarray(errors[k][c][:-1], dtype=float) for k in METRICS if c in errors[k]})
        tv, pv = MC.extract_predictions(ens, exp, c, "density")
        if len(tv):
            e = pv.mean(0) - tv
            d.update(sse_r=np.sum(e ** 2), n_r=len(tv), fin_r=abs(e[-1]) * 100, rmse_r=np.sqrt(np.mean(e ** 2)) * 100,
                     bias_r=np.mean(e) * 100)
        tv, pv = MC.extract_predictions(ens, exp, c, "grain")
        if len(tv):
            p = pv.mean(0)
            d.update(n_g=len(tv), fin_g=abs(p[-1] / tv[-1] - 1) * 100,
                     rmse_g=np.sqrt(np.mean((p / tv - 1) ** 2)) * 100, bias_g=np.mean(p / tv - 1) * 100)
        out[c] = d
    return out


def metrics_from(pc, cases):
    """Table 4 metrics (ensemble mean) from the per-condition e_c over `cases`."""
    out = {}
    for k in METRICS:
        v = [pc[c][k] for c in cases if k in pc[c]]
        out[k] = float(np.mean(v)) if v else np.nan
    return out


def member_metrics(pc, cases):
    """Table 4 metrics of each member's own prediction (array over members) from the per-condition e_c over `cases`."""
    out = {}
    for k in METRICS:
        v = [pc[c][k + "_members"] for c in cases if k + "_members" in pc[c]]
        out[k] = np.mean(np.array(v), axis=0) if v else None
    return out


def train_fit(run, ens, exp):
    """Final training loss (median, max over members); ensemble-mean density RMSE [pp] and grain RMSE [%] over the
    training conditions (t > 0)."""
    L = final_training_loss(run)
    pc = per_case(ens, exp, list(exp["cases_train"]))
    er = np.sqrt(sum(d.get("sse_r", 0) for d in pc.values()) / sum(d.get("n_r", 0) for d in pc.values())) * 100
    gs = [(d["rmse_g"] ** 2, d["n_g"]) for d in pc.values() if "n_g" in d]
    eg = np.sqrt(sum(a * n for a, n in gs) / sum(n for _, n in gs))
    return {"train_loss_median": float(np.median(L)), "train_loss_max": float(L.max()), "train_rho_rmse_pp": er,
            "train_g_rmse_pct": eg}


def log10_at_density(rho, v, q, ci):
    """Per member: log10 of v at density q, interpolated along the member's rollout of condition ci (nan if the
    rollout does not pass q)."""
    return np.array([np.log10(np.interp(q, rho[m, :, ci], v[m, :, ci]))
                     if rho[m, :, ci].min() <= q <= rho[m, :, ci].max() else np.nan
                     for m in range(len(rho))])


def t_dependence(ens, exp, mat):
    """log10 k and D change from the coldest to the hottest training temperature at fixed densities (median over
    members), test-mode rollouts. The stored D and k of node n are evaluated at the state of node n - 1, so they are
    paired with the density of node n - 1."""
    rho = np.asarray(ens["gbl_density"])[:, :-1]
    out = {}
    for lo, hi, qs in TPAIRS[mat]:
        a, b = exp["case_list"].index(lo), exp["case_list"].index(hi)
        for key, name in (("k_g", "k"), ("D_rho", "D")):
            v = np.asarray(ens[key]).mean(axis=(3, 4))[:, 1:]
            for q in qs:
                change = log10_at_density(rho, v, q, b) - log10_at_density(rho, v, q, a)
                out[f"log10 {name} {hi.removeprefix('case_')}/{lo.removeprefix('case_')} @rho={q}"] = \
                    float(np.nanmedian(change))
    return out


def k_trend(ens, exp, mat):
    """Change of the learned grain-growth coefficient k during the hold at the Figs. 9-11 test condition: k at the end
    of the hold / k at the first grain-size observation, geometric mean over the members (test-mode rollout)."""
    case = SYSTEM[mat]["case"]
    ci = exp["case_list"].index(case)
    t = np.asarray(ens["time"])[0]
    k_g = np.asarray(ens["k_g"])
    logk = np.log(k_g[:, :, ci].reshape(k_g.shape[0], k_g.shape[1], -1).mean(axis=-1))   # mean over the grid cells
    tg = np.asarray(exp[case]["time_grain"], dtype=float).ravel()
    t_first = float(tg[tg > 0].min())
    ratio = np.exp(np.mean(logk[:, -1] - np.array([np.interp(t_first, t, lk) for lk in logk])))
    return {f"k end/first grain obs @{case.removeprefix('case_')}": float(ratio)}


def evaluate():
    """Per arm: Table 4 metrics, training fit, learned temperature dependence; per test condition and arm: e_c and the
    density / grain errors; effect sizes (paired per-member ratios, ablated / full)."""
    rows, effects, percase_rows = [], [], []
    for mat, label in MATS:
        missing = [rel(arm, mat) for arm in ARMS if not os.path.exists(
            os.path.join(MC.RUNS_ROOT, rel(arm, mat), "checkpoints", f"Datamt_test_epoch{EPOCH}_pytree.hdf5"))]
        if missing:
            raise FileNotFoundError(f"{label}: no test-mode rollout Datamt_test_epoch{EPOCH}_pytree.hdf5 in "
                                    + ", ".join(f"{MC.RUNS_ROOT}/{r}" for r in missing))
        cases = list(MC.load_data(rel("full", mat))["cases_test"])
        PC = {}
        for arm in ARMS:
            r = rel(arm, mat)
            ens, exp = MC.load_rollout(r, EPOCH), MC.load_data(r)
            pc = PC[arm] = per_case(ens, exp, cases)
            m = MC.compute_metrics(r, EPOCH)
            mine = metrics_from(pc, cases)
            for k in METRICS:   # the per-condition errors must reproduce the Table 4 metric
                assert np.isclose(mine[k], m[k], rtol=1e-9, equal_nan=True), (r, k, mine[k], m[k])
            row = {"material": label, "arm": arm, **{k: m[k] for k in METRICS},
                   **{k + "_member_sd": m[k + "_member_sd"] for k in METRICS}}
            row.update(train_fit(r, ens, exp))
            row.update(t_dependence(ens, exp, mat))
            row.update(k_trend(ens, exp, mat))
            rows.append(row)
            for c in cases:
                d = pc[c]
                percase_rows.append({"material": label, "case": c, "arm": arm,
                                     **{k: d.get(k, np.nan) for k in (*METRICS, "rmse_r", "bias_r", "fin_r", "rmse_g",
                                                                       "bias_g", "fin_g")}})
        # effect sizes: paired per-member ratios; mean +/- sample sd over the members
        mem_full = member_metrics(PC["full"], cases)
        for arm in ABLATIONS:
            mem_arm = member_metrics(PC[arm], cases)
            for k in METRICS:
                mr = mem_arm[k] / mem_full[k]
                effects.append({"material": label, "arm": arm, "metric": k, "ratio": float(mr.mean()),
                                "ratio_sd": float(np.std(mr, ddof=1)),
                                "member_ratios": " ".join(f"{x:.3f}" for x in mr)})
    return rows, effects, percase_rows


def figure(effects):
    """Fig. 12."""
    S.apply()
    fig, axes = plt.subplots(3, 3, figsize=(S.WIDTH, 12.5), gridspec_kw={"height_ratios": [1, 1, 1.05], "hspace": 0.5,
                                                                         "wspace": 0.24})
    vals = [e["ratio"] + sgn * e["ratio_sd"] for e in effects for sgn in (-1, 1)]
    ylo, yhi = min(vals + [0.5]) / 1.15, max(vals + [2.0]) * 1.15
    for j, (mat, label) in enumerate(MATS):
        ax_r, ax_g, ax_e = axes[:, j]
        for row, ax in enumerate((ax_r, ax_g, ax_e)):   # panel letters: (a-c) density, (d-f) grain, (g-i) effect sizes
            S.panel_letter(ax, "abcdefghi"[3 * row + j], x=-0.16, y=1.03)
        res = {arm: MC.load_selected_case(rel(arm, mat), EPOCH, SYSTEM[mat]["case"]) for arm in ARMS}
        obs = res["full"]
        for ax, q, t_obs, y_obs in ((ax_r, "rho", obs["rho_t_exp"], obs["rho_exp"]),
                                    (ax_g, "grain", obs["grain_t_exp"], obs["grain_exp"])):
            x_lim = 1.06 * t_obs.max()
            for arm in ARMS:
                r = res[arm]
                k = r["time"] <= x_lim
                full = arm == "full"
                ax.plot(r["time"][k], r[f"{q}_mean"][k], color=FULL_COLOR if full else COLORS[arm],
                        lw=2.6 if full else 2.2, ls="-" if full else "--", zorder=4 if full else 3)
            ax.plot(t_obs, y_obs, "o", ms=7, mfc="white", mec=FULL_COLOR, mew=1.5, zorder=6)
            ax.set_xlim(-0.035 * x_lim, x_lim)
            if j == 1:
                ax.set_xlabel(S.TIME_LABEL)
        ax_r.set_title(f"{SYSTEM[mat]['dataset_name']}\n{SYSTEM[mat]['condition']}")
        if j == 0:
            ax_r.set_ylabel(S.DENSITY_LABEL)
            ax_g.set_ylabel(S.GRAIN_LABEL)

        ax_e.axhline(1.0, color="0.45", lw=1.2, zorder=1)
        for i_arm, arm in enumerate(ABLATIONS):
            for i, k in enumerate(METRICS):
                e = next(x for x in effects if x["material"] == label and x["arm"] == arm and x["metric"] == k)
                x = i + (i_arm - 1) * 0.22
                ax_e.plot([x, x], [e["ratio"] - e["ratio_sd"], e["ratio"] + e["ratio_sd"]],
                          color=COLORS[arm], lw=2.6, solid_capstyle="round", zorder=2)
                ax_e.plot(x, e["ratio"], "o", ms=9, color=COLORS[arm], mec="white", mew=1.5, zorder=3)
        ax_e.set_yscale("log")
        ax_e.set_ylim(ylo, yhi)
        ticks = [t for t in (0.25, 0.5, 1, 2, 4, 8) if ylo <= t <= yhi]
        ax_e.set_yticks(ticks)
        ax_e.set_yticklabels([f"{t:g}×" for t in ticks])
        ax_e.minorticks_off()
        ax_e.set_xlim(-0.5, len(METRICS) - 0.5)
        ax_e.set_xticks(range(len(METRICS)))
        ax_e.set_xticklabels([MC.COLUMN_LABEL[k] for k in METRICS], fontsize=S.LABEL)
        ax_e.set_title("Test-set error, ablated / full")
        if j == 0:
            ax_e.set_ylabel("Ratio\n(< 1: ablation better)")

    handles = [Line2D([], [], color=FULL_COLOR, lw=2.6, label=ARM_LABEL["full"])]
    handles += [Line2D([], [], color=COLORS[a], lw=2.2, ls="--", marker="o", ms=8, label=ARM_LABEL[a])
                for a in ABLATIONS]
    handles.append(Line2D([], [], ls="none", marker="o", ms=7, mfc="white", mec=FULL_COLOR, mew=1.5,
                          label="measured (test data)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.025), **S.LEGEND_KW)
    fig.subplots_adjust(top=0.93, bottom=0.06, left=0.09, right=0.99)
    os.makedirs(os.path.dirname(PNG), exist_ok=True)
    fig.savefig(PNG, bbox_inches="tight")
    plt.close(fig)
    print("wrote", PNG)


def main():
    rows, effects, percase_rows = evaluate()
    print("Table 4 metrics (ensemble mean +- member sd); training fit")
    for r in rows:
        print(f"{r['material']:5s} {r['arm']:8s}  "
              + "  ".join(f"{k} {r[k]:6.2f} +- {r[k + '_member_sd']:5.2f}" for k in METRICS)
              + f"  | train loss {r['train_loss_median']:.4f} (max {r['train_loss_max']:.4f})"
              + f"  train rho {r['train_rho_rmse_pp']:.2f} pp, G {r['train_g_rmse_pct']:.1f} %")
    print("\nlearned temperature dependence of k and D (median over members); change of k during the hold")
    for r in rows:
        print(f"{r['material']:5s} {r['arm']:8s}  " + "  ".join(
            f"{k}: {v:.3f}" for k, v in r.items() if k.startswith(("log10 ", "k end/"))))
    print("\neffect sizes, ablated / full (mean +- sd over the members)")
    for e in effects:
        print(f"{e['material']:5s} {e['arm']:8s} {e['metric']:10s} ratio {e['ratio']:.2f} +- {e['ratio_sd']:.2f}"
              f"  (members {e['member_ratios']})")
    print("\nper test condition: e_c [%] of the Table 4 columns | ensemble-mean density RMSE, bias, final-time error [pp]"
          " | grain RMSE, bias, final-time error [%]")
    for p in percase_rows:
        print(f"{p['material']:5s} {p['case']:20s} {p['arm']:8s}  " + "  ".join(f"{k} {p[k]:6.2f}" for k in METRICS)
              + f"  | rho {p['rmse_r']:5.2f} {p['bias_r']:+6.2f} {p['fin_r']:5.2f}"
              + f"  | G {p['rmse_g']:5.1f} {p['bias_g']:+6.1f} {p['fin_g']:5.1f}")
    figure(effects)


if __name__ == "__main__":
    main()
