"""Table 1 and Fig. 3: the experimental data of the three material systems.

  Table 1  initial state, observation counts and provenance per condition   -> paper_plot/data_table.tex (LaTeX)
                                                                              and paper_plot/data_table.png (image)
  Fig. 3   experimental design and train/test split                         -> paper_plot/experimental_design_train_test_map.png

Both read the condition-split pickles of the runs (input/Exp_data_*/case_comb_*.pkl, which hold every condition of each
dataset and its train/test split); Table 1 also reads the per-material grain0 of input/case_setup_<mat>.yaml.
Prints, per material, the number of conditions, the density / grain-size observation counts, G0 and rho0.

Table 1: a cell gives n_rho/n_G = observations at t > 0; the t = 0 row of the pickles is the initial state, not an
observation. Provenance (figures, reported initial-state values) was read from the source papers and is checked against
the pickles below:
  Gupta 1971  p. 25: compacts presintered 900 C / 1 h, sorted to 1.66-1.67 g/cm3 (theoretical density not stated;
              3.58 g/cm3 assumed, input/Gupta_data.py); calcined powder ~0.2 um (Fig. 1). rho: Fig. 2; G: Fig. 3.
  Han 2001    p. 459: green relative density 0.60 +- 0.1 (as printed) for all compositions, Archimedes, TD 5.67 g/cm3;
              powder mean particle size 0.26 um. rho: Fig. 1 (1200 C) and Fig. 2 (120 min); G: Fig. 3 (1200 C).
  Laha 1971   Sec. 7: initial porosity 0.371-0.379 / 0.307-0.319 / 0.330-0.338 / 0.321-0.326 (0 / 2.31 / 4.25 / 8.8 mol%);
              p. 288: initial grain size "less than 2 um". porosity: Fig. 2a-d; G: Fig. 1a-d.

Fig. 3: one panel per material, hold temperature x composition. Filled / open circle = training / testing condition;
the label gives the quantities observed at t > 0. The shaded cell is the testing condition of the model comparison
(Figs. 9-11), chosen without model results: among the testing conditions with grain-size data, the one
farthest from every training condition (Euclidean distance in temperature and composition, each scaled by its range),
ties going to the higher temperature.

usage: python analysis/data_table.py      (no JAX needed)
"""
import os
import pickle
import sys
from decimal import Decimal, ROUND_HALF_UP

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_model_comparison as MC   # noqa: E402  (SYSTEMS 'case': the condition of Figs. 9-11)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TEX = os.path.join(ROOT, 'paper_plot', 'data_table.tex')
TABLE_PNG = os.path.join(ROOT, 'paper_plot', 'data_table.png')
FIG3_PNG = os.path.join(ROOT, 'paper_plot', 'experimental_design_train_test_map.png')

SYSTEMS = [
    dict(name='Gupta', title=r'(a) MgO', cite=r'Gupta~\cite{Gupta1971}', source='Gupta (1971)',
         pkl='input/Exp_data_Gupta/case_comb_MgO-145-155-165.pkl', dopant=None, comp_head='', xlabel='',
         rho0_range={None: (1.66 / 3.58, 1.67 / 3.58)}),
    dict(name='Han', title=r'(b) Al-doped ZnO', cite=r'Han et al.~\cite{Han2001}', source='Han et al. (2001)',
         pkl='input/Exp_data_Han/case_comb_AlZnO.pkl', dopant='mol% Al', comp_head=r'Al (mol\%)',
         xlabel=r'$x_{\mathrm{Al}}$, mol%',
         rho0_reported=(0.60, '0.60')),   # one value for all compositions ("0.60 +- 0.1"): (value, text in Table 1)
    dict(name='Laha', title=r'(c) CaO-doped ThO$_2$', cite=r'Laha and Das~\cite{Laha1971}', source='Laha and Das (1971)',
         pkl='input/Exp_data_Laha/case_comb_inter1315160p4p.pkl', dopant='mol% CaO', comp_head=r'CaO (mol\%)',
         xlabel=r'$x_{\mathrm{CaO}}$, mol%',
         rho0_range={0.0: (1 - 0.379, 1 - 0.371), 2.31: (1 - 0.319, 1 - 0.307),
                     4.25: (1 - 0.338, 1 - 0.330), 8.8: (1 - 0.326, 1 - 0.321)}),
]
NCOL_T = 5   # temperature columns of Table 1 (the most hold temperatures of any material)


def load(s):
    """Comb pickle of one material and its condition names (train + test)."""
    with open(os.path.join(ROOT, s['pkl']), 'rb') as f:
        d = pickle.load(f)
    cases = [c for c in d if c.startswith('case_') and isinstance(d[c], dict)]
    assert sorted(cases) == sorted(d['cases_train'] + d['cases_test']), f"{s['name']}: comb pickle != train + test"
    return d, cases


# ---- Table 1 ----------------------------------------------------------------------------------------------------
def f3(x):
    """Round half up to 3 decimals (0.6765 -> 0.677)."""
    return str(Decimal(repr(round(x, 9))).quantize(Decimal('0.001'), ROUND_HALF_UP))


def comp_label(x):
    """Composition [mol%] as written in Table 1; '8.8' as in the source (not '8.80')."""
    return 'Undoped' if x is None else ('0' if x == 0 else ('8.8' if abs(x - 8.8) < 1e-9 else f'{x:.2f}'))


def g0_label(g_m):
    """G0 [m] in um, one decimal unless two are needed."""
    um = g_m * 1e6
    return f'{um:.1f}' if abs(um * 10 - round(um * 10)) < 1e-9 else f'{um:.2f}'


def table_rows(data):
    """Per material: temperatures, rows [composition, rho0, G0, n_rho/n_G at each temperature] and totals (conditions,
    density / grain-size observations); the pickle values are checked against the source papers (module docstring)."""
    blocks, totals = [], [0, 0, 0]
    for s, (d, cases) in zip(SYSTEMS, data):
        with open(os.path.join(ROOT, 'input', f"case_setup_{s['name']}.yaml")) as f:
            grain0 = float(yaml.safe_load(f)['grain0'])

        temps = sorted({d[c]['Temperature'] for c in cases})
        comps = sorted({None if s['dopant'] is None else d[c][s['dopant']] for c in cases},
                       key=lambda x: -1 if x is None else x)
        assert len(temps) <= NCOL_T

        cell, rho0, stat = {}, {}, [0, 0, 0]
        for c in cases:
            v = d[c]
            x = None if s['dopant'] is None else v[s['dopant']]
            assert v['time_rho'][0] == 0.0
            n_r = len(v['rho']) - 1
            n_g = 0
            if 'grain' in v:
                assert v['time_grain'][0] == 0.0
                assert abs(v['grain'][0] - grain0) < 1e-12, f'{c}: pickle G(t=0) {v["grain"][0]} != YAML grain0 {grain0}'
                n_g = len(v['grain']) - 1
            rho0.setdefault(x, set()).add(round(float(v['rho'][0]), 9))
            cell[(x, v['Temperature'])] = f'{n_r}/{n_g}'
            for t in (stat, totals):
                t[0] += 1
                t[1] += n_r
                t[2] += n_g

        # rho0 text, checked against the pickle t = 0 value
        rho0_txt = {}
        for x in comps:
            (r0,) = rho0[x]                                     # one rho0 per composition
            if 'rho0_range' in s:
                lo, hi = s['rho0_range'][x]
                assert abs(r0 - 0.5 * (lo + hi)) < 1e-9, f"{s['name']} {x}: pickle rho0 {r0} != midpoint {0.5 * (lo + hi)}"
                rho0_txt[x] = f3(r0)
            else:
                val, txt = s['rho0_reported']
                assert abs(r0 - val) < 1e-9
                rho0_txt[x] = txt

        rows = [[comp_label(x), rho0_txt[x], g0_label(grain0)] + [cell.get((x, T), '') for T in temps] for x in comps]
        blocks.append(dict(system=s, temps=temps, rows=rows, stat=stat))
        print(f"{s['name']:6s} {stat[0]:2d} cond {stat[1]:3d}/{stat[2]:3d}"
              f"   G0 {grain0 * 1e6:g} um   rho0 {', '.join(rho0_txt[x] for x in comps)}")

    print(f'all    {totals[0]} conditions, {totals[1]} density + {totals[2]} grain observations')
    return blocks


def table_tex(blocks):
    """Table 1 as LaTeX (table environment with caption) -> paper_plot/data_table.tex."""
    lines = []
    for k, b in enumerate(blocks):
        s, temps, stat = b['system'], b['temps'], b['stat']
        lines.append(rf"\multicolumn{{{3 + NCOL_T}}}{{@{{}}l}}{{\textit{{{s['title']}}}: {s['cite']}}} \\")
        lines.append(f"{s['comp_head']} & & & " + ' & '.join(str(T) for T in temps)
                     + ' & ' * (NCOL_T - len(temps)) + r' \\')
        lines.append(rf'\cmidrule(l){{4-{3 + len(temps)}}}')
        for row in b['rows']:
            lines.append(' & '.join(row + [''] * (NCOL_T - len(temps))) + r' \\')
        lines.append(r'\addlinespace[2pt]')
        lines.append(rf'\multicolumn{{{3 + NCOL_T}}}{{@{{}}l}}{{\footnotesize Total: {stat[0]} conditions, {stat[1]}/{stat[2]} '
                     rf'observations.}} \\')
        if k < len(blocks) - 1:
            lines.append(r'\midrule')

    body = '\n'.join(lines)
    tex = rf"""% Generated by analysis/data_table.py from input/Exp_data_*/case_comb_*.pkl; rerun it instead of editing numbers.
% Needs \usepackage{{booktabs}}. Change the citation keys Gupta1971, Han2001 and Laha1971 to those of your bibliography.
\begin{{table}}[htbp]
\centering
\caption{{Experimental data for each material system and processing condition. Each cell gives $n_\rho/n_G$, the
numbers of density and grain-size observations at $t>0$, digitized from each source.
$\rho_0$ is the relative density before the isothermal hold reported in each
source. $G_0$ is not reported in any source; the starting-powder particle size (MgO, Al-doped ZnO) or the stated
upper bound (CaO-doped ThO$_2$) is used.}}
\label{{tab:data}}
\small
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}l{'c' * (2 + NCOL_T)}@{{}}}}
\toprule
Composition & $\rho_0$ & $G_0$ ($\mu$m) & \multicolumn{{{NCOL_T}}}{{c}}{{$n_\rho/n_G$ at hold temperature ($^\circ$C)}} \\
 & measured & assumed & \multicolumn{{{NCOL_T}}}{{c}}{{digitized}} \\
\midrule
{body}
\bottomrule
\end{{tabular*}}
\end{{table}}
"""
    os.makedirs(os.path.dirname(TEX), exist_ok=True)
    with open(TEX, 'w') as f:
        f.write(tex)
    print(f'wrote {TEX}')


def table_png(blocks):
    """Table 1 as an image, laid out as the compiled LaTeX table (without the caption) -> paper_plot/data_table.png."""
    x_comp, x_rho, x_g0 = 0.0, 0.25, 0.37
    x_t = [0.50 + 0.11 * i for i in range(NCOL_T)]   # temperature columns
    half = 0.045                                     # half width of a temperature column
    x_right = x_t[-1] + half
    # vertical layout in units of one text line: header 0.8 + 1 + 0.8; per material 0.8 + 1 + 0.4 + rows + 1.1 + 0.7
    height = 2.6 + sum(4.0 + len(b['rows']) for b in blocks)
    rc = {"font.size": 10, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
          "mathtext.fontset": "dejavusans"}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(8.5, 0.24 * height))
        ax.axis('off')
        ax.set_xlim(0, 1)
        ax.set_ylim(height, 0)
        renderer = fig.canvas.get_renderer()

        def rule(y, lw, x0=0.0, x1=x_right):
            ax.plot([x0, x1], [y, y], color='black', lw=lw, clip_on=False)

        def text(x, y, s, ha='center', **kw):
            return ax.text(x, y, s, ha=ha, va='center', **kw)

        y = 0.0
        rule(y, 1.5)
        y += 0.8
        text(x_comp, y, 'Composition', ha='left')
        text(x_rho, y, r'$\rho_0$')
        text(x_g0, y, r'$G_0$ ($\mu$m)')
        text(np.mean(x_t), y, r'$n_\rho/n_G$ at hold temperature (°C)')
        y += 1
        text(x_rho, y, 'measured')
        text(x_g0, y, 'assumed')
        text(np.mean(x_t), y, 'digitized')
        y += 0.8
        rule(y, 1.0)
        for k, b in enumerate(blocks):
            s, temps, stat = b['system'], b['temps'], b['stat']
            y += 0.8
            title = text(x_comp, y, s['title'], ha='left', style='italic')
            x_end = title.get_window_extent(renderer).transformed(ax.transData.inverted()).x1
            text(x_end, y, f": {s['source']}", ha='left')
            y += 1
            text(x_comp, y, s['comp_head'].replace('\\%', '%'), ha='left')
            for x, T in zip(x_t, temps):
                text(x, y, str(T))
            rule(y + 0.5, 0.6, x_t[0] - half, x_t[len(temps) - 1] + half)
            y += 0.4
            for row in b['rows']:
                y += 1
                text(x_comp, y, row[0], ha='left')
                text(x_rho, y, row[1])
                text(x_g0, y, row[2])
                for x, cell in zip(x_t, row[3:]):
                    text(x, y, cell)
            y += 1.1
            text(x_comp, y, f"Total: {stat[0]} conditions, {stat[1]}/{stat[2]} observations.", ha='left', fontsize=8.5)
            y += 0.7
            rule(y, 1.5 if k == len(blocks) - 1 else 1.0)

        # crop to the drawn text and rules, measured with a renderer at the saving dpi (a new one after set_dpi)
        fig.set_dpi(300)
        renderer = fig.canvas.get_renderer()
        content = Bbox.union([a.get_window_extent(renderer) for a in ax.texts + ax.lines])
        os.makedirs(os.path.dirname(TABLE_PNG), exist_ok=True)
        fig.savefig(TABLE_PNG, dpi=300, facecolor='white',
                    bbox_inches=content.transformed(fig.dpi_scale_trans.inverted()).padded(0.1))
        plt.close(fig)
    print(f'wrote {TABLE_PNG}')


# ---- Fig. 3 -----------------------------------------------------------------------------------------------------
def design(s, d, cases):
    """Compositions, temperatures and the training / testing / with-grain-data conditions as (composition, T) pairs
    (composition '' for MgO)."""
    def comp(c):
        return '' if s['dopant'] is None else d[c][s['dopant']]

    def cond(c):
        return comp(c), d[c]['Temperature']

    x_vals = sorted({comp(c) for c in cases})
    y_vals = sorted({d[c]['Temperature'] for c in cases})
    train = {cond(c) for c in d['cases_train']}
    test = {cond(c) for c in d['cases_test']}
    grain = {cond(c) for c in cases if 'grain' in d[c] and len(d[c]['grain']) > 1}
    return x_vals, y_vals, train, test, grain


def select_comparison_condition(x_vals, y_vals, train_conds, test_conds, grain_conds):
    """The testing condition of Figs. 9-11 (rule in the module docstring), as a one-element set; figure() checks that
    it is SYSTEMS 'case' of plot_model_comparison.py."""
    candidates = [c for c in test_conds if c in grain_conds]

    if x_vals != [""]:
        x_min, x_max = min(x_vals), max(x_vals)
        x_range = x_max - x_min if x_max > x_min else 1.0
    else:
        x_range = 1.0

    y_min, y_max = min(y_vals), max(y_vals)
    y_range = y_max - y_min if y_max > y_min else 1.0

    best_cond = None
    max_d = -1.0

    for c in candidates:
        cx, cy = c
        min_d_train = float('inf')
        for t in train_conds:
            tx, ty = t
            dy = (cy - ty) / y_range
            dx = (cx - tx) / x_range if x_vals != [""] else 0.0
            d = np.sqrt(dx**2 + dy**2)
            if d < min_d_train:
                min_d_train = d

        if min_d_train > max_d:
            max_d = min_d_train
            best_cond = c
        elif min_d_train == max_d:
            if cy > best_cond[1]:
                best_cond = c

    return {best_cond} if best_cond else set()


def plot_design_map(ax, x_vals, y_vals, train_conds, test_conds, grain_conds, xlabel, title):
    """One panel of Fig. 3: a grid cell per (composition, temperature) with a filled (training) or open (testing)
    marker, the observed quantities, and the shaded model-comparison condition."""
    comparison_conds = select_comparison_condition(x_vals, y_vals, train_conds, test_conds, grain_conds)

    n_col = len(x_vals)
    n_row = len(y_vals)

    xpos = np.arange(n_col)
    ypos = np.arange(n_row)

    ax.set_xlim(-0.5, n_col - 0.5)
    ax.set_ylim(n_row - 0.5, -0.5)

    # Grid
    for x in np.arange(-0.5, n_col + 0.5, 1):
        ax.axvline(x, color="0.75", lw=1.0, zorder=0)

    for y in np.arange(-0.5, n_row + 0.5, 1):
        ax.axhline(y, color="0.75", lw=1.0, zorder=0)

    marker_y_offset = -0.10
    text_y_offset = 0.25

    for j, T in enumerate(y_vals):
        for i, x in enumerate(x_vals):
            condition = (x, T)

            if condition in comparison_conds:
                rect = plt.Rectangle(
                    (i - 0.5, j - 0.5), 1, 1,
                    facecolor="#EFEFEF", edgecolor="#6F6F6F", linewidth=1.5, zorder=1
                )
                ax.add_patch(rect)

            if condition in train_conds:
                ax.scatter(
                    i, j + marker_y_offset,
                    s=150, marker="o", facecolor="0.15", edgecolor="0.15", linewidth=1.5, zorder=3,
                )
            elif condition in test_conds:
                ax.scatter(
                    i, j + marker_y_offset,
                    s=150, marker="o", facecolor="white", edgecolor="0.15", linewidth=2.0, zorder=3,
                )
            else:
                continue

            if condition in grain_conds:
                quantity = r"$\rho,\ G$"
            else:
                quantity = r"$\rho$"

            ax.text(
                i, j + text_y_offset, quantity,
                ha="center", va="center", fontsize=15, fontweight="bold", color="0.25", zorder=4
            )

    if xlabel:
        ax.set_xticks(xpos)
        ax.set_xticklabels([str(val) for val in x_vals], fontsize=15)
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_xlabel(xlabel, fontsize=17, labelpad=15)
    else:
        ax.set_xticks([])

    ax.set_yticks(ypos)
    ax.set_yticklabels([str(T) for T in y_vals], fontsize=15)

    ax.set_ylabel("Temperature, °C", fontsize=17, labelpad=12)

    ax.set_title(title, fontsize=16, fontweight="normal", y=1.20)

    ax.tick_params(axis="both", which="both", length=0)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
        spine.set_color("0.3")


def figure(data):
    """Fig. 3."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    for ax, s, (d, cases) in zip(axes, SYSTEMS, data):
        conds = design(s, d, cases)
        case = next(m['case'] for m in MC.SYSTEMS if m['mat'] == s['name'])
        shaded = {('' if s['dopant'] is None else d[case][s['dopant']], d[case]['Temperature'])}
        assert select_comparison_condition(*conds) == shaded, \
            f"{s['name']}: the shaded condition of Fig. 3 is not {case}, the condition of Figs. 9-11"
        plot_design_map(ax, *conds, s['xlabel'], s['title'])

    training_handle = Line2D(
        [0], [0], marker="o", linestyle="none", markersize=10,
        markerfacecolor="0.15", markeredgecolor="0.15", label="Training data"
    )
    testing_handle = Line2D(
        [0], [0], marker="o", linestyle="none", markersize=10,
        markerfacecolor="white", markeredgecolor="0.15", markeredgewidth=2, label="Testing data"
    )
    comparison_handle = Line2D(
        [0], [0], marker="s", linestyle="none", markersize=12,
        markerfacecolor="#EFEFEF", markeredgecolor="#6F6F6F", markeredgewidth=1.5, label="Architecture-comparison case"
    )
    leg = fig.legend(
        handles=[training_handle, testing_handle, comparison_handle],
        loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3, frameon=True, fontsize=15,
        handletextpad=0.7, columnspacing=2.0
    )
    leg.get_frame().set_linewidth(1.0)

    fig.subplots_adjust(wspace=0.4, bottom=0.15)
    os.makedirs(os.path.dirname(FIG3_PNG), exist_ok=True)
    fig.savefig(FIG3_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f'wrote {FIG3_PNG}')


def main():
    data = [load(s) for s in SYSTEMS]
    blocks = table_rows(data)
    table_tex(blocks)
    table_png(blocks)
    figure(data)


if __name__ == '__main__':
    main()
