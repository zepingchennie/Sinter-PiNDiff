"""Table 3: empirical coverage of the Sinter-PiNDiff ensemble bands.

For each material and observable, the fraction of the test observations (t > 0) that lie within mean +- 2 sd and
mean +- 3 sd of the ensemble (population sd, ddof 0, as the bands of Figs. 4-11), with each member's rollout linearly
interpolated in time at the observation.

Reads output/output_PiNDiff_table4/<mat>/checkpoints/{Datamt_test_epoch1000_pytree,data_test}.hdf5 (RUNS["PiNDiff"]
of analysis/plot_model_comparison.py).
Writes paper_plot/uncertainty_coverage_table.png; prints the totals and, per test condition, the number of
observations outside the bands.

usage: python analysis/calculate_coverage.py
"""
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")   # the rollout pickles hold JAX arrays; reading them needs no GPU

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_model_comparison as MC   # noqa: E402  (Table 4 runs and loaders)

PNG = os.path.join(MC.PAPER_PLOT_DIR, "uncertainty_coverage_table.png")
EPOCH = 1000
SCALE = {"density": 100.0, "grain": 1.0e6}   # SI -> % T.D., um


def coverage():
    """Rows (material, observable, N, n within 2 sd, fraction, n within 3 sd, fraction) and, per test condition, the
    number of observations outside the 2 sd and 3 sd bands; prints both."""
    table_data, per_condition = [], []
    for system in MC.SYSTEMS:
        name, run = system["dataset_name"], MC.RUNS["PiNDiff"][system["mat"]]
        ens = MC.load_rollout(run, EPOCH)
        exp_test = MC.load_data(run)
        for prop in ("density", "grain"):
            all_true, all_pred = [], []
            for case_name in exp_test["cases_test"]:
                obs, pred = MC.extract_predictions(ens, exp_test, case_name, prop)
                if len(obs) == 0:
                    continue
                true_vals, pred_vals = obs * SCALE[prop], pred.T * SCALE[prop]   # pred_vals: (observations, members)
                all_true.extend(true_vals)
                all_pred.extend(pred_vals)
                d = np.abs(true_vals - pred_vals.mean(axis=1))
                sd = pred_vals.std(axis=1, ddof=0)
                per_condition.append(dict(material=name, observable=prop, condition=case_name, n=len(d),
                                          outside_2sigma=int(np.sum(d > 2 * sd)),
                                          outside_3sigma=int(np.sum(d > 3 * sd))))

            n_test = len(all_true)
            if n_test == 0:
                table_data.append((name, prop, 0, 0, 0.0, 0, 0.0))
                continue
            all_true = np.asarray(all_true)
            all_pred = np.asarray(all_pred)                  # (observations, members)
            diffs = np.abs(all_true - all_pred.mean(axis=1))
            stds = all_pred.std(axis=1, ddof=0)              # population sd (ddof 0), as the +-3 sd bands of Figs. 4-11
            n_2sigma = np.sum(diffs <= 2 * stds)
            n_3sigma = np.sum(diffs <= 3 * stds)
            f_2sigma, f_3sigma = n_2sigma / n_test, n_3sigma / n_test
            table_data.append((name, prop, n_test, n_2sigma, f_2sigma, n_3sigma, f_3sigma))
            print(f'{name:18s} {prop:8s} N={n_test:3d}  2sd {n_2sigma}/{n_test} ({100*f_2sigma:.1f}%)  '
                  f'3sd {n_3sigma}/{n_test} ({100*f_3sigma:.1f}%)  members={all_pred.shape[1]}')

    print("\nper test condition: observations outside the +-2 sd / +-3 sd band")
    for c in per_condition:
        print(f"  {c['material']:18s} {c['observable']:8s} {c['condition']:20s} n={c['n']:2d}  "
              f"outside 2sd {c['outside_2sigma']:2d}  outside 3sd {c['outside_3sigma']:2d}")
    return table_data


def draw_table(table_data):
    """Table 3 image."""
    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(8.5, 3.5))
    ax.axis('off')

    def text(x, y, s, ha):
        ax.text(x, y, s, ha=ha, va='center', transform=ax.transAxes)

    def rule(y, lw):
        ax.plot([0, 1.05], [y, y], color='black', lw=lw, transform=ax.transAxes, clip_on=False)

    cols_x = [0.0, 0.25, 0.45, 0.70, 0.95]
    y_top = 1.06
    y_head = 0.95
    y_bot = 0.85
    row_h = 0.12

    rule(y_top, 1.5)
    text(cols_x[0], y_head, "Material system", 'left')
    text(cols_x[1], y_head, "Observable", 'left')
    text(cols_x[2], y_head, "Test points", 'center')
    text(cols_x[3], y_head, r"Within $\pm2\sigma$", 'center')
    text(cols_x[4], y_head, r"Within $\pm3\sigma$", 'center')
    rule(y_bot, 1.0)

    y = y_bot - row_h + 0.02
    last_mat = None
    for mat, prop, n, n2, f2, n3, f3 in table_data:
        if n == 0:
            s2, s3 = "-", "-"
        else:
            s2 = f"{n2}/{n} ({f2*100:.1f}%)"
            s3 = f"{n3}/{n} ({f3*100:.1f}%)"
        if last_mat is not None and last_mat != mat:
            y -= 0.03
            rule(y + row_h / 2, 0.5)
            y -= 0.03
        if prop == "density":   # material name vertically centred on its two rows
            text(cols_x[0], y - row_h / 2, mat, 'left')
        text(cols_x[1], y, "Density" if prop == "density" else "Grain size", 'left')
        text(cols_x[2], y, str(n), 'center')
        text(cols_x[3], y, s2, 'center')
        text(cols_x[4], y, s3, 'center')
        last_mat = mat
        y -= row_h
    y -= 0.03
    rule(y + row_h / 2, 1.5)

    os.makedirs(os.path.dirname(PNG), exist_ok=True)
    plt.savefig(PNG, dpi=300, bbox_inches='tight', facecolor="white")
    plt.close(fig)
    print("wrote", PNG)


def main():
    draw_table(coverage())


if __name__ == '__main__':
    main()
