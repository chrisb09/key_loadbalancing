#!/usr/bin/env python3
"""
plot_benchmark_findings.py
==========================
Generates local publication-quality figures for key_loadbalancing benchmark findings:
  - benchmark_timings.png (.pdf, .pgf)
  - benchmark_overhead_comparison.png (.pdf, .pgf)
  - cpu_96core_boxplots.png (.pdf, .pgf)
  - cpu_96core_bar_comparison.png (.pdf, .pgf)

Follows the thesis-figures-guide textwidth invariant (5.9055 in) while applying
a well-proportioned, uncrowded font hierarchy.
"""

import argparse
import sys
from pathlib import Path

# Add thesis_style search path (read-only import from gitlab/sourcecode)
thesis_src = Path.home() / "Master-Thesis" / "gitlab" / "sourcecode"
if thesis_src.exists():
    sys.path.insert(0, str(thesis_src))

try:
    import thesis_style as ts
    ts.apply()
    HAS_THESIS_STYLE = True
except Exception as e:
    print(f"[Notice] thesis_style not loaded ({e}), using standalone matplotlib style.")
    HAS_THESIS_STYLE = False
    import matplotlib
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TEXTWIDTH_IN = 5.9055


def save_figure(fig, stem: Path):
    """Save figure with thesis_style if available, else standard savefig."""
    if HAS_THESIS_STYLE:
        ts.save(fig, stem)
    else:
        fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")


def plot_benchmark_timings(output_dir: Path) -> None:
    """2-panel bar chart: tagged control vs natural keys.

    Left panel:  CPU inference (192x108, 1 run)
    Right panel: GPU inference (1920x1080, 10 replicates)
    """
    cpu_runs = [
        {"label": "direct", "control_ms": 3350.012, "natural_ms": 3854.552},
        {"label": "CMI",    "control_ms": 2996.827, "natural_ms": 3978.372},
    ]
    gpu_runs = [
        {"label": "direct", "control_ms": 1632.21,  "natural_ms": 3167.15},
        {"label": "CMI",    "control_ms": 1641.97,  "natural_ms": 3967.10},
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(TEXTWIDTH_IN, 3.4),
        sharey=True,
    )
    fig.subplots_adjust(top=0.72, bottom=0.15, left=0.13, right=0.98, wspace=0.10)

    panel_data = [
        (axes[0], cpu_runs, "CPU Inference (192x108, 1 Run)"),
        (axes[1], gpu_runs, "GPU Inference (1920x1080, 10 Reps)"),
    ]

    bar_colors = {"Tagged Control": "#5B8FF9", "Natural Keys": "#E8A87C"}
    width = 0.35

    for ax, runs, subtitle in panel_data:
        x = np.arange(len(runs))
        labels = [r["label"] for r in runs]

        ctrl_bars = ax.bar(
            x - width / 2, [r["control_ms"] for r in runs], width,
            label="Tagged Control", color=bar_colors["Tagged Control"]
        )
        nat_bars = ax.bar(
            x + width / 2, [r["natural_ms"] for r in runs], width,
            label="Natural Keys", color=bar_colors["Natural Keys"]
        )

        for bar, run in zip(nat_bars, runs):
            overhead = 100 * (run["natural_ms"] / run["control_ms"] - 1)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 70,
                f"+{overhead:.1f}%",
                ha="center", va="bottom",
                fontsize=8.0,
            )

        ax.set_xticks(x, labels, fontsize=8.5)
        ax.set_title(subtitle, fontsize=9.0, pad=5)
        ax.set_ylim(0, 4800)
        ax.tick_params(axis="both", labelsize=8.5)

    axes[0].set_ylabel("Steady ML Step Time (ms)", fontsize=9.0)

    # Suptitle and clean non-overlapping legend
    fig.suptitle("Steady ML Step Time: Tagged Control vs. Natural Keys", fontsize=10.0, y=0.97)
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, lbls,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.88),
        ncol=2,
        fontsize=8.5,
        frameon=False,
    )

    save_figure(fig, output_dir / "benchmark_timings")
    plt.close(fig)
    print("[+] Saved benchmark_timings")


def plot_benchmark_overhead_comparison(output_dir: Path) -> None:
    """Grouped bar chart: Predicted vs measured steady ML-step overhead."""
    runs = [
        {
            "label": "CPU\ndirect",
            "control_ms": 3350.012,
            "natural_ms": 3854.552,
            "random_overhead": 61.5449,
            "pattern_overhead": 83.3333,
        },
        {
            "label": "CPU\nCMI",
            "control_ms": 2996.827,
            "natural_ms": 3978.372,
            "random_overhead": 61.5449,
            "pattern_overhead": 83.3333,
        },
        {
            "label": "GPU\ndirect",
            "control_ms": 1632.21,
            "natural_ms": 3167.15,
            "random_overhead": 141.0277,
            "pattern_overhead": 100.0,
        },
        {
            "label": "GPU\nCMI",
            "control_ms": 1641.97,
            "natural_ms": 3967.10,
            "random_overhead": 141.0277,
            "pattern_overhead": 150.0,
        },
    ]

    for run in runs:
        run["measured_overhead"] = 100 * (run["natural_ms"] / run["control_ms"] - 1)

    labels = [run["label"] for run in runs]
    x = np.arange(len(runs))
    width = 0.24

    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 3.2), constrained_layout=True)

    ax.bar(x - width, [run["random_overhead"] for run in runs], width,
           label="Random-Key Expected Overhead", color="#5B8FF9")
    ax.bar(x, [run["pattern_overhead"] for run in runs], width,
           label="Deterministic Key-Pattern Overhead", color="#F6BD16")
    ax.bar(x + width, [run["measured_overhead"] for run in runs], width,
           label="Measured Steady Runtime Overhead", color="#61DDAA")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylabel("Overhead vs. Tagged Control (%)", fontsize=9.0)
    ax.set_title("Predicted Load Imbalance Overhead vs. Measured Runtime Overhead",
                 fontsize=9.5, pad=10)
    ax.set_ylim(0, 175)
    ax.tick_params(axis="both", labelsize=8.5)

    # Place legend in upper-left inside axis where CPU bars are low
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.9)

    save_figure(fig, output_dir / "benchmark_overhead_comparison")
    plt.close(fig)
    print("[+] Saved benchmark_overhead_comparison")


def plot_cpu_96core_boxplots(df_raw: pd.DataFrame, output_dir: Path) -> None:
    """3-panel boxplot panel across threading strategies."""
    fig, axes = plt.subplots(
        1, 3,
        figsize=(TEXTWIDTH_IN, 2.9),
        sharey=True,
        constrained_layout=True,
    )
    strategies_info = [
        ("dynamic", "Dynamic Balanced\n(TPQ × Intra = 96)", "#5B8FF9"),
        ("intra_only", "Intra-Only\n(TPQ = 1, Intra = 96)", "#F6BD16"),
        ("tpq_only", "TPQ-Only\n(TPQ = 96, Intra = 1)", "#E84A5F"),
    ]

    for ax, (strat, title, color) in zip(axes, strategies_info):
        sub_df = df_raw[df_raw["strategy"] == strat]
        node_counts = sorted(sub_df["db_nodes"].unique())
        box_data = [sub_df[sub_df["db_nodes"] == n]["step_ms"].values
                    for n in node_counts]

        ax.boxplot(box_data, tick_labels=node_counts, patch_artist=True,
                   boxprops=dict(facecolor=color, alpha=0.7),
                   medianprops=dict(color="black", linewidth=1.5))
        ax.set_title(title, fontsize=8.5, pad=6)
        ax.set_xlabel("DB Nodes", fontsize=8.5)
        ax.tick_params(axis="both", labelsize=8.0)

    axes[0].set_ylabel("Steady ML Step Time (ms)", fontsize=8.5)

    save_figure(fig, output_dir / "cpu_96core_boxplots")
    plt.close(fig)
    print("[+] Saved cpu_96core_boxplots")


def plot_cpu_96core_bar_comparison(df_raw: pd.DataFrame, output_dir: Path) -> None:
    """Grouped bar chart: median latency across nodes & strategies."""
    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 3.2), constrained_layout=True)
    nodes = [1, 3, 4, 5, 6, 7, 8]
    x = np.arange(len(nodes))
    width = 0.26

    strat_colors = {
        "dynamic": "#5B8FF9",
        "intra_only": "#F6BD16",
        "tpq_only": "#E84A5F",
    }
    strat_labels = {
        "dynamic": "Dynamic Balanced (TPQ×Intra=96)",
        "intra_only": "Intra-Only (TPQ=1, Intra=96)",
        "tpq_only": "TPQ-Only (TPQ=96, Intra=1)",
    }
    offsets = {"dynamic": -width, "intra_only": 0, "tpq_only": width}

    for strat in ["dynamic", "intra_only", "tpq_only"]:
        meds, stds = [], []
        for n in nodes:
            sub = df_raw[(df_raw["db_nodes"] == n) & (df_raw["strategy"] == strat)]["step_ms"]
            if len(sub) > 0:
                meds.append(np.median(sub))
                stds.append(np.std(sub, ddof=1))
            else:
                meds.append(0)
                stds.append(0)

        ax.bar(x + offsets[strat], meds, width, yerr=stds, capsize=3,
               label=strat_labels[strat], color=strat_colors[strat], alpha=0.85)

    ax.set_xticks(x, [f"{n} N" for n in nodes], fontsize=8.5)
    ax.set_ylabel("Steady ML Step Median Latency (ms)", fontsize=9.0)
    ax.set_title(
        "CPU ML Step Latency Across DB Node Counts and Threading Strategies\n(96-Core Physical DB Nodes)",
        fontsize=9.5, pad=8
    )
    ax.set_ylim(0, 130000)
    ax.tick_params(axis="both", labelsize=8.5)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.9)

    save_figure(fig, output_dir / "cpu_96core_bar_comparison")
    plt.close(fig)
    print("[+] Saved cpu_96core_bar_comparison")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate key_loadbalancing benchmark figures.")
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory to write output figures (default: current directory)",
    )
    args = parser.parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_benchmark_timings(output_dir)
    plot_benchmark_overhead_comparison(output_dir)

    raw_csv_path = output_dir / "cpu_96core_raw_samples.csv"
    if raw_csv_path.exists():
        df_raw = pd.read_csv(raw_csv_path)
        print(f"Loaded {len(df_raw)} raw step samples from {raw_csv_path.name}")
        plot_cpu_96core_boxplots(df_raw, output_dir)
        plot_cpu_96core_bar_comparison(df_raw, output_dir)
    else:
        print(f"WARNING: {raw_csv_path.name} not found – skipping cpu_96core figures.")


if __name__ == "__main__":
    main()
