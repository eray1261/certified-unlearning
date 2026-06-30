#!/usr/bin/env python3
"""
ICML 2025 Camera-Ready Figures
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ast
from pathlib import Path

# =============================================================================
# ICML FORMATTING SETTINGS
# =============================================================================
plt.rcParams.update({
    'font.size': 9,
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'Liberation Serif'],
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'axes.labelsize': 9,
    'axes.titlesize': 10,
    'axes.linewidth': 0.8,
    'legend.fontsize': 8,
    'legend.title_fontsize': 8.5,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'figure.dpi': 600,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.dpi': 600,
    'savefig.format': 'pdf',
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'lines.linewidth': 1.5,
    'lines.markersize': 4,
    'grid.linewidth': 0.5,
    'grid.alpha': 0.3,
})

# Custom color palette (colorblind safe, print friendly)
COLORS = {
    'M0': '#888888',      # Gray
    'M1': '#000000',      # Black
    'GradAscent': '#D62728',  # Red
    'NPO': '#FF7F0E',     # Orange
    'RMU': '#2CA02C',     # Green
}

# Marker styles for differentiation
MARKERS = {
    'MMD': 'o',
    'Energy': 's',
}

OUTPUT_DIR = Path("icml_figures")
OUTPUT_DIR.mkdir(exist_ok=True)

# =============================================================================
# FIGURE 1: Behavioral Forgetting Results
# =============================================================================

def figure1_behavioral_forgetting():
    """Behavioral forgetting across unlearning methods"""
    df = pd.read_csv("behavioral_results.csv")
    df_plot = df[df['split'].isin([
        'forget_exact',
        'forget_paraphrase_rule',
        'forget_paraphrase_llm'
    ])]

    pivot = df_plot.pivot(index='model', columns='split', values='token_f1')
    model_order = ['M0', 'M1', 'Mu_GradAscent', 'Mu_NPO', 'Mu_RMU']
    pivot = pivot.reindex(model_order)

    pivot.columns = ['Exact', 'Rule Para.', 'LLM Para.']
    pivot.index = ['M₀', 'M₁', 'GradAscent', 'NPO', 'RMU']

    fig, ax = plt.subplots(figsize=(5.0, 3.5))

    n_groups = len(pivot)
    n_bars = len(pivot.columns)
    bar_width = 0.25
    x_pos = np.arange(n_groups)

    # consistent colorblind-safe palette
    palette = sns.color_palette("colorblind", n_bars)

    for i, col in enumerate(pivot.columns):
        offset = (i - 1) * bar_width
        ax.bar(
            x_pos + offset,
            pivot[col],
            width=bar_width,
            color=palette[i],
            edgecolor='black',
            linewidth=0.5,
            label=col,
            zorder=3
        )

    ax.set_xlabel('Model')
    ax.set_ylabel('Token F1 Score')
    ax.set_ylim(0, 1.0)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(pivot.index)

    ax.legend(
        loc='upper left',
        fontsize=8,
        frameon=True,
        framealpha=0.9,
        borderpad=0.3,
        labelspacing=0.3,
        handlelength=1.2,
        handletextpad=0.4
    )


    # separator between baseline/exposed vs unlearned
    ax.axvline(1.5, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)

    # subtle grid for readability
    ax.grid(axis='y', alpha=0.25, linestyle='--', linewidth=0.6, zorder=0)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figure1.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.savefig(OUTPUT_DIR / 'figure1.png', dpi=600, bbox_inches='tight', pad_inches=0.02)
    plt.close()

# =============================================================================
# FIGURE 2: Certification Heatmap
# =============================================================================
def figure2_certification_heatmap():
    """Certification results across prompt sets"""
    df = pd.read_csv("results_summary.csv")
    df = df[df['baseline'] == 'M1'].copy()

    df['method'] = df['unlearned'].str.replace('Mu_', '', regex=False)

    df['prompt_clean'] = (
        df['prompt_set']
        .str.replace('_Mu', '', regex=False)
        .str.replace('_', ' ')
        .str.title()
    )

    pivot = df.pivot_table(
        index='prompt_clean',
        columns='method',
        values='n_rejected',
        aggfunc='first'
    )

    method_order = ['GradAscent', 'NPO', 'RMU']
    prompt_order = [
        'Control',
        'Forget Exact',
        'Forget Paraphrase Rule',
        'Forget Paraphrase Llm',
        'Retain'
    ]

    pivot = pivot.reindex(columns=method_order)
    pivot = pivot.reindex([p for p in prompt_order if p in pivot.index])

    pivot.index = [
        'Control',
        'Forget (Exact)',
        'Forget (Rule)',
        'Forget (LLM)',
        'Retain'
    ]
    pivot.columns = ['GradAscent', 'NPO', 'RMU']

    fig, ax = plt.subplots(figsize=(5.5, 4.0))

    # discrete white → blue colormap
    from matplotlib.colors import LinearSegmentedColormap
    colors_list = [
        '#ffffff',
        '#d4e6f1',
        '#a9cce3',
        '#7fb3d5',
        '#5499c7',
        '#2980b9'
    ]
    cmap = LinearSegmentedColormap.from_list(
        'custom_blues',
        colors_list,
        N=6
    )

    im = ax.imshow(
        pivot.values,
        cmap=cmap,
        aspect='auto',
        vmin=0,
        vmax=5
    )

    # annotations
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(
                j, i,
                f'{int(pivot.iloc[i, j])}',
                ha='center',
                va='center',
                fontsize=10,
                alpha=0.55 if i == 0 else 1.0  # mute control row
            )

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    ax.set_xlabel('Unlearning Method')
    ax.set_ylabel('Prompt Set')

    # divider below control row
    ax.hlines(
        0.5,
        -0.5,
        len(pivot.columns) - 0.5,
        colors='black',
        linewidth=1.5
    )

    # colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label('Rejected Layers (of 5)', fontsize=9)
    cbar.set_ticks(range(6))
    cbar.ax.tick_params(labelsize=9)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figure2.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.savefig(OUTPUT_DIR / 'figure2.png', dpi=600, bbox_inches='tight', pad_inches=0.02)
    plt.close()


# =============================================================================
# FIGURE 4: Layer-wise Analysis
# =============================================================================

def figure3_layerwise_pvalues():
    """Layer-wise p-values for certification"""
    df = pd.read_csv("results_summary.csv")
    df = df[(df['prompt_set'].str.contains('forget_exact')) & (df['baseline'] == 'M1')].copy()
    df['method'] = df['unlearned'].apply(lambda x: x.split('_')[-1] if '_' in x else x)
    df = df[df['method'].isin(['GradAscent', 'NPO', 'RMU'])]
    
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    
    method_colors = {'GradAscent': 'orange', 'NPO': 'blue', 'RMU': 'green'}
    method_markers = {'GradAscent': 'o', 'NPO': 's', 'RMU': '^'}
    method_linestyles = {'GradAscent': ':', 'NPO': '-', 'RMU': '-'}
    
    # Plot in order: NPO (bottom), GradAscent (middle), RMU (top)
    for method in ['NPO', 'GradAscent', 'RMU']:
        method_data = df[df['method'] == method].iloc[0]
        
        mmd_pvals = ast.literal_eval(method_data['mmd_pvals'])
        layers = ast.literal_eval(method_data['layers'])


        
        # Convert to -log10(p), cap at 4
        mmd_log = [min(-np.log10(max(p, 1e-4)), 4) for p in mmd_pvals]
        
        ax.plot(layers, mmd_log, 
                color=method_colors[method], 
                marker=method_markers[method],
                linestyle=method_linestyles[method],
                linewidth=1.5, 
                markersize=6,
                label=method)
    
    # Significance threshold
    ax.axhline(-np.log10(0.05), color='red', linestyle=':', 
               linewidth=1.2, alpha=0.6, label='α = 0.05')
    
    ax.set_xlabel('Layer Index')
    ax.set_ylabel('−log₁₀(p-value)')
    ax.grid(True, alpha=0.15, linestyle='--', linewidth=0.5)
    ax.set_xticks(layers)
    ax.set_ylim(-0.2, 4.2)
    ax.legend(loc='best', frameon=False, fontsize=9)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figure3.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.savefig(OUTPUT_DIR / 'figure3.png', dpi=600, bbox_inches='tight', pad_inches=0.02)
    plt.close()


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    print("Generating ICML 2025 camera-ready figures...")
    print("=" * 60)
    
    figure1_behavioral_forgetting()
    print("✓ Figure 1: Behavioral forgetting saved")
    
    figure2_certification_heatmap()
    print("✓ Figure 2: Certification heatmap saved")
    
    
    figure3_layerwise_pvalues()
    print("✓ Figure 3: Layer-wise p-values saved")
    
    
    print("\n" + "=" * 60)
    print(f"All figures saved to: {OUTPUT_DIR}/")
    print("Format: PDF (vector) and PNG (600 DPI)")
    print("Style: ICML 2025 camera-ready")

if __name__ == "__main__":
    main()