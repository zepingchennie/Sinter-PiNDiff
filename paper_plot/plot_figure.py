import numpy as np
import matplotlib.pyplot as plt
import os
import matplotlib.patheffects as pe


'''
This the code used to create figure_densitya nd figure_grain_size. 
Both are used only for visualization in the introduction of the paper.
'''

# Create directory if it doesn't exist
out_dir = '/home/zeping/projects/PiNDiff_sintering_isothermal/paper_plot'
os.makedirs(out_dir, exist_ok=True)

# Setup font styles
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']

fig1, ax1 = plt.subplots(figsize=(4.5, 3.75))
fig2, ax2 = plt.subplots(figsize=(4.5, 3.75))

# Data parameters
t = np.linspace(0, 10, 200)

# Carefully chosen points to match the visual
t_large = np.array([0.5, 1.2, 2.5, 4.0, 5.5, 7.5, 9.0])
t_small = np.array([1.8, 3.2, 4.8, 6.5, 8.2, 9.7])

# Colors
colors = ['#1a4fa3', '#ef7a08', '#d61b71'] # Blue, Orange, Pink
fill_colors = ['#dce6f5', '#fae5d1', '#f8d9e7'] # Light colors for fill

def decay(t, k, y_max):
    return y_max - (y_max - 0.05) * np.exp(-k * t)

# --- Top Subplot: Density ---
for i, (k, y_max) in enumerate(zip([0.9, 0.7, 0.5], [0.93, 0.75, 0.50])):
    y = decay(t, k, y_max)
    
    # Fill between
    std = 0.04 * (1 - np.exp(-k * t))
    ax1.fill_between(t, y - std, y + std, color=fill_colors[i], alpha=1.0, edgecolor='none')
    
    # Line
    ax1.plot(t, y, color=colors[i], linewidth=1.5)
    
    # Small dots (on the line)
    y_small = decay(t_small, k, y_max)
    ax1.plot(t_small, y_small, 'o', color=colors[i], markersize=3.5)
    
    # Large hollow circles (with some noise)
    noise = np.array([-0.01, 0.02, -0.01, 0.01, -0.01, 0.01, -0.01]) * (i+1)*0.5
    y_large = decay(t_large, k, y_max) + noise
    
    # Ensure they are not plotted below 0
    y_large = np.maximum(y_large, 0.01)
    
    ax1.plot(t_large, y_large, 'o', markerfacecolor='white', markeredgecolor=colors[i], 
             markeredgewidth=2, markersize=7, zorder=3)

ax1.set_title(r'Density $\mathbf{\rho(t)}$', fontsize=16, fontweight='bold', pad=15, color='#111b3d')
ax1.set_ylabel('Density', fontsize=14, fontweight='bold', color='#111b3d')
ax1.set_xlabel('Time', fontsize=14, fontweight='bold', color='#111b3d')

ax1.set_ylim(0, 1.05)
ax1.set_xlim(0, 10.5)
ax1.set_yticks([])
ax1.set_xticks([]) # Hide x ticks for now, we'll draw axis arrows below

# --- Bottom Subplot: Grain size ---
for i, (k, y_max) in enumerate(zip([0.6, 0.5, 0.4], [0.85, 0.55, 0.25])):
    y = decay(t, k, y_max)
    
    # Fill between
    std = 0.05 * (1 - np.exp(-k * t))
    ax2.fill_between(t, y - std, y + std, color=fill_colors[i], alpha=1.0, edgecolor='none')
    
    # Line
    ax2.plot(t, y, color=colors[i], linewidth=1.5)
    
    # Small dots
    y_small = decay(t_small, k, y_max)
    ax2.plot(t_small, y_small, 'o', color=colors[i], markersize=3.5)
    
    # Large hollow circles
    noise = np.array([0.01, -0.01, 0.02, -0.01, 0.01, -0.01, 0.01]) * (i+1)*0.5
    y_large = decay(t_large, k, y_max) + noise
    
    # Ensure they are not plotted below 0
    y_large = np.maximum(y_large, 0.01)
    
    ax2.plot(t_large, y_large, 'o', markerfacecolor='white', markeredgecolor=colors[i], 
             markeredgewidth=2, markersize=7, zorder=3)

ax2.set_title(r'Grain size $\mathbf{G(t)}$', fontsize=16, fontweight='bold', pad=15, color='#111b3d')
ax2.set_ylabel('Grain size', fontsize=14, fontweight='bold', color='#111b3d')
ax2.set_xlabel('Time', fontsize=14, fontweight='bold', color='#111b3d')

ax2.set_ylim(0, 0.95)
ax2.set_xlim(0, 10.5)
ax2.set_yticks([])
ax2.set_xticks([])

# --- Styling axes for both subplots ---
for ax in [ax1, ax2]:
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_color('#111b3d')
    ax.spines['bottom'].set_color('#111b3d')
    ax.tick_params(axis='y', length=6, width=1.5, colors='#111b3d')
    
    # Arrow heads at the end of axes
    # x-axis arrow
    ax.plot(1, 0, ">", color='#111b3d', markersize=7, transform=ax.get_yaxis_transform(), clip_on=False)
    # y-axis arrow
    ax.plot(0, 1, "^", color='#111b3d', markersize=7, transform=ax.get_xaxis_transform(), clip_on=False)

fig1.tight_layout(pad=3.0)
fig1.savefig(os.path.join(out_dir, 'figure_density.png'), dpi=300, bbox_inches='tight')

fig2.tight_layout(pad=3.0)
fig2.savefig(os.path.join(out_dir, 'figure_grain_size.png'), dpi=300, bbox_inches='tight')
print(f"Plots saved successfully to {out_dir}")
