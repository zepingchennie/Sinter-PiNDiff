import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

fig, axes = plt.subplots(1, 3, figsize=(15, 6))

def select_architecture_comparison(x_vals, y_vals, train_conds, test_conds, grain_conds):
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

def plot_table(ax, x_vals, y_vals, train_conds, test_conds, grain_conds, xlabel, title):
    arch_conds = select_architecture_comparison(x_vals, y_vals, train_conds, test_conds, grain_conds)
    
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

            if condition in arch_conds:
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

# 1. Gupta
gupta_x = [""]
gupta_y = [1450, 1500, 1550, 1600, 1650]
gupta_train = {("", 1450), ("", 1550), ("", 1650)}
gupta_test = {("", 1500), ("", 1600)}
gupta_grain = {("", 1450), ("", 1500), ("", 1550), ("", 1600)}
plot_table(axes[0], gupta_x, gupta_y, gupta_train, gupta_test, gupta_grain, "", "(a) Pure MgO")

# 2. Han
han_x = [0.00, 0.08, 0.32, 0.60, 1.20]
han_y = [1100, 1200, 1300, 1400]
han_train = {
    (0.00, 1200), (0.32, 1200), (1.20, 1200),
    (0.00, 1100), (0.32, 1100), (1.20, 1100),
    (0.00, 1400), (0.32, 1400), (1.20, 1400)
}
han_all = {(x, y) for x in han_x for y in han_y}
han_test = han_all - han_train
han_grain = {(x, 1200) for x in han_x}
plot_table(axes[1], han_x, han_y, han_train, han_test, han_grain, r"$x_{\mathrm{Al}}$, mol%", "(b) Al-doped ZnO")

# 3. Laha
laha_x = [0.00, 2.31, 4.25, 8.80]
laha_y = [1300, 1400, 1500, 1550, 1600]
laha_train = {
    (0.00, 1300), (4.25, 1300),
    (0.00, 1500), (4.25, 1500),
    (0.00, 1600), (4.25, 1600),
}
laha_all = {(x, y) for x in laha_x for y in laha_y}
laha_test = laha_all - laha_train
laha_grain = {(x, y) for x in laha_x for y in [1500, 1550, 1600]}
plot_table(axes[2], laha_x, laha_y, laha_train, laha_test, laha_grain, r"$x_{\mathrm{CaO}}$, mol%", "(c) CaO-doped ThO$_2$")

# Global Legend
training_handle = Line2D(
    [0], [0], marker="o", linestyle="none", markersize=10,
    markerfacecolor="0.15", markeredgecolor="0.15", label="Training data"
)
testing_handle = Line2D(
    [0], [0], marker="o", linestyle="none", markersize=10,
    markerfacecolor="white", markeredgecolor="0.15", markeredgewidth=2, label="Testing data"
)
arch_handle = Line2D(
    [0], [0], marker="s", linestyle="none", markersize=12,
    markerfacecolor="#EFEFEF", markeredgecolor="#6F6F6F", markeredgewidth=1.5, label="Architecture-comparison case"
)

# Place legend in the bottom center of the whole figure
leg = fig.legend(
    handles=[training_handle, testing_handle, arch_handle],
    loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3, frameon=True, fontsize=15,
    handletextpad=0.7, columnspacing=2.0
)
leg.get_frame().set_linewidth(1.0)

fig.subplots_adjust(wspace=0.4, bottom=0.15)
plt.savefig("/home/zeping/projects/PiNDiff_sintering_isothermal/paper_plot/experimental_design_train_test_map.png", dpi=300, bbox_inches="tight")
