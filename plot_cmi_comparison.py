#!/usr/bin/env python3
"""
plot_cmi_comparison.py
======================
Generates focused comparison graphics for CMI SmartSim (input_{r}_0 schema):
1. cmi_work_vs_time_overhead.png:
   Compares structural work overhead (+83.3% CPU, +150% GPU) against measured
   steady ML-step runtime overhead (+32.8% CPU, +141.6% GPU) with 10-replicate whiskers.

2. cmi_lb_work_vs_time.png:
   Compares workload balance LB_work (0.545 CPU, 0.400 GPU) against measured
   time balance LB_time (0.753 CPU, 0.417 GPU) relative to ideal balance (1.000).
"""

import sys
from pathlib import Path

# Add thesis_style search path
thesis_src = Path.home() / "Master-Thesis" / "gitlab" / "sourcecode"
if thesis_src.exists():
    sys.path.insert(0, str(thesis_src))

import thesis_style as ts
ts.apply()

import matplotlib.pyplot as plt
import numpy as np
import analyze_replicates as ar


def _parse_manifest(job_list_path: Path):
    jobs = []
    if not job_list_path.exists():
        return jobs
    for line in job_list_path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 4:
            jobs.append({
                "rep": int(parts[0]),
                "interface": parts[1],
                "variant": parts[2],
                "job_id": int(parts[3]),
            })
    return jobs


def _cmi_pairs_from_manifest(job_list_path: Path):
    jobs = _parse_manifest(job_list_path)
    if not jobs:
        return None
    res = ar.analyze_job_mapping(jobs)
    ctrl_runs = {r["rep"]: r["run_median"] for r in res.get(("cpp", "balanced_control"), [])}
    nat_runs = {r["rep"]: r["run_median"] for r in res.get(("cpp", "natural"), [])}
    common_reps = sorted(set(ctrl_runs.keys()) & set(nat_runs.keys()))
    if not common_reps:
        return None
    overheads = [100.0 * (nat_runs[rep] / ctrl_runs[rep] - 1.0) for rep in common_reps]
    lb_times = [ctrl_runs[rep] / nat_runs[rep] for rep in common_reps]
    return {
        "reps_count": len(common_reps),
        "ctrl_median": float(np.median([ctrl_runs[r] for r in common_reps])),
        "nat_median": float(np.median([nat_runs[r] for r in common_reps])),
        "overheads": np.array(overheads),
        "lb_times": np.array(lb_times),
    }


def get_gpu_replicate_data():
    """Extract CMI pairwise replicate metrics for GPU.

    Prefers the fresh CMI-only campaign (gpu_cmi_replicates_jobs.txt); falls back
    to the original mixed GPU campaign (gpu_replicates_jobs.txt).
    """
    data = _cmi_pairs_from_manifest(Path("gpu_cmi_replicates_jobs.txt"))
    if data is not None:
        data["source"] = "gpu_cmi"
        return data
    data = _cmi_pairs_from_manifest(Path("gpu_replicates_jobs.txt"))
    if data is not None:
        data["source"] = "gpu_mixed"
        return data
    raise RuntimeError("No GPU CMI replicate data found in either manifest.")


def get_cpu_replicate_data():
    """Extract CPU CMI metrics from 10-replicate suite if completed, else fallback."""
    jobs = []
    job_list_path = Path("cpu_cmi_replicates_jobs.txt")
    if job_list_path.exists():
        for line in job_list_path.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 4:
                jobs.append({
                    "rep": int(parts[0]),
                    "interface": parts[1],
                    "variant": parts[2],
                    "job_id": int(parts[3])
                })
        res = ar.analyze_job_mapping(jobs)
        ctrl_runs = {r["rep"]: r["run_median"] for r in res.get(("cpp", "balanced_control"), [])}
        nat_runs = {r["rep"]: r["run_median"] for r in res.get(("cpp", "natural"), [])}
        common_reps = sorted(set(ctrl_runs.keys()) & set(nat_runs.keys()))
        if common_reps:
            overheads = [100.0 * (nat_runs[rep] / ctrl_runs[rep] - 1.0) for rep in common_reps]
            lb_times = [ctrl_runs[rep] / nat_runs[rep] for rep in common_reps]
            return {
                "has_reps": True,
                "reps_count": len(common_reps),
                "ctrl_median": float(np.median([ctrl_runs[r] for r in common_reps])),
                "nat_median": float(np.median([nat_runs[r] for r in common_reps])),
                "overheads": np.array(overheads),
                "lb_times": np.array(lb_times),
            }

    # Fallback to exploratory baseline (1 run, 4 steady steps)
    return {
        "has_reps": False,
        "reps_count": 1,
        "ctrl_median": 2996.827,
        "nat_median": 3978.372,
        "overheads": np.array([32.75]),
        "lb_times": np.array([2996.827 / 3978.372]),
    }


def _bar_geometry():
    """Horizontal bar layout.

    Bars are 80% of the original width (0.42) and the gap between the two bars
    is 40% of the original gap, so the pair sits closer together.
    """
    old_w = 0.42
    new_w = old_w * 0.8
    old_gap = 1.0 - old_w
    new_gap = old_gap * 0.4
    half = (new_w + new_gap) / 2.0
    return new_w, [-half, half]


FIG_HEIGHT = 1.5  # ~half of the previous 2.25 in


def _annotate_base(ax, x, text, y_base):
    """Place a value label just above the x-axis, on a small white patch."""
    ax.text(
        x, y_base, text, ha="center", va="bottom", fontsize=8.0, zorder=5,
        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85),
    )


def plot_cmi_overhead(gpu_data, cpu_data, output_dir: Path):
    """2-panel figure: Work Overhead vs Measured Runtime Overhead (%)."""
    fig, axes = plt.subplots(1, 2, figsize=(ts.TEXTWIDTH_IN, FIG_HEIGHT), constrained_layout=True)
    width, (x0, x1) = _bar_geometry()

    c_work = "#1f77b4"    # Steel blue for structural workload
    c_time = "#ff7f0e"    # Warm orange for measured execution time

    # Panel 1: CPU CMI (48 ranks, 8 DB nodes)
    cpu_work_overhead = (11.0 / 6.0 - 1.0) * 100.0  # +83.33%
    cpu_overall_overhead = (cpu_data["nat_median"] / cpu_data["ctrl_median"] - 1.0) * 100.0

    ax_cpu = axes[0]
    ax_cpu.bar(
        [x0], [cpu_work_overhead],
        width=width,
        color=[c_work],
        edgecolor="black", linewidth=0.5,
    )
    if cpu_data["has_reps"] and len(cpu_data["overheads"]) > 1:
        cpu_err_low = cpu_overall_overhead - np.min(cpu_data["overheads"])
        cpu_err_high = np.max(cpu_data["overheads"]) - cpu_overall_overhead
        ax_cpu.bar(
            [x1], [cpu_overall_overhead],
            width=width,
            yerr=[[cpu_err_low], [cpu_err_high]],
            capsize=3.5,
            error_kw={"elinewidth": 1.0, "ecolor": "black"},
            color=[c_time],
            edgecolor="black", linewidth=0.5,
        )
        cpu_title_sub = f"CMI Scheme ({cpu_data['reps_count']} Replicates)"
    else:
        ax_cpu.bar(
            [x1], [cpu_overall_overhead],
            width=width,
            color=[c_time],
            edgecolor="black", linewidth=0.5,
        )
        cpu_title_sub = "CMI Scheme (4 Steady Steps)"

    _annotate_base(ax_cpu, x0, f"+{cpu_work_overhead:.1f}%", 3)
    _annotate_base(ax_cpu, x1, f"+{cpu_overall_overhead:.1f}%", 3)

    ax_cpu.set_xticks([x0, x1])
    ax_cpu.set_xticklabels(["Workload\nOverhead", "Measured\nRuntime"], fontsize=8.5)
    ax_cpu.set_ylabel("Overhead vs. Control (%)", fontsize=7.5)
    ax_cpu.set_title("CPU Benchmark (48 Ranks, 8 DB Nodes)", fontsize=8.5, pad=4)
    ax_cpu.set_xlim(-0.6, 0.6)
    ax_cpu.set_ylim(0, 168)
    ax_cpu.set_yticks([0, 50, 100, 150])
    ax_cpu.tick_params(axis="both", labelsize=8.0)

    # Panel 2: GPU CMI (48 ranks, 6 DB nodes, 24 GPUs)
    gpu_work_overhead = (5.0 / 2.0 - 1.0) * 100.0   # +150.0%
    gpu_overheads = gpu_data["overheads"]
    gpu_overall_overhead = (gpu_data["nat_median"] / gpu_data["ctrl_median"] - 1.0) * 100.0 # 141.61%

    err_low = gpu_overall_overhead - np.min(gpu_overheads)
    err_high = np.max(gpu_overheads) - gpu_overall_overhead

    ax_gpu = axes[1]
    ax_gpu.bar(
        [x0], [gpu_work_overhead],
        width=width,
        color=[c_work],
        edgecolor="black", linewidth=0.5,
        label="Workload Overhead"
    )
    ax_gpu.bar(
        [x1], [gpu_overall_overhead],
        width=width,
        yerr=[[err_low], [err_high]],
        capsize=3.5,
        error_kw={"elinewidth": 1.0, "ecolor": "black"},
        color=[c_time],
        edgecolor="black", linewidth=0.5,
        label="Measured Runtime"
    )

    _annotate_base(ax_gpu, x0, f"+{gpu_work_overhead:.1f}%", 3)
    _annotate_base(ax_gpu, x1, f"+{gpu_overall_overhead:.1f}%", 3)

    ax_gpu.set_xticks([x0, x1])
    ax_gpu.set_xticklabels(["Workload\nOverhead", "Measured\nRuntime"], fontsize=8.5)
    ax_gpu.set_ylabel("")
    ax_gpu.set_title("GPU Benchmark (48 Ranks, 24 GPUs)", fontsize=8.5, pad=4)
    ax_gpu.set_xlim(-0.6, 0.6)
    ax_gpu.set_ylim(0, 168)
    ax_gpu.set_yticks([0, 50, 100, 150])
    ax_gpu.tick_params(axis="both", labelsize=8.0)

    ts.save(fig, output_dir / "cmi_overhead_cpu_gpu")
    plt.close(fig)
    print("[+] Saved cmi_overhead_cpu_gpu")


def plot_cmi_lb(gpu_data, cpu_data, output_dir: Path):
    """2-panel figure: Workload Balance LB_work vs Time Balance LB_time."""
    fig, axes = plt.subplots(1, 2, figsize=(ts.TEXTWIDTH_IN, FIG_HEIGHT), sharey=True, constrained_layout=True)
    width, (x0, x1) = _bar_geometry()

    c_work = "#1f77b4"    # Classic steel blue for work balance
    c_time = "#ff7f0e"    # Warm orange for time balance

    # Panel 1: CPU CMI
    cpu_lb_work = 6.0 / 11.0       # 0.545
    cpu_lb_overall = cpu_data["ctrl_median"] / cpu_data["nat_median"]

    ax_cpu = axes[0]
    ax_cpu.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, zorder=1)
    ax_cpu.text(0.0, 0.985, "Ideal Balance (1.00)", ha="center", va="top", fontsize=7.0, color="gray")

    ax_cpu.bar(
        [x0], [cpu_lb_work],
        width=width,
        color=[c_work],
        edgecolor="black", linewidth=0.5,
        zorder=2,
    )

    if cpu_data["has_reps"] and len(cpu_data["lb_times"]) > 1:
        cpu_lb_err_low = cpu_lb_overall - np.min(cpu_data["lb_times"])
        cpu_lb_err_high = np.max(cpu_data["lb_times"]) - cpu_lb_overall
        ax_cpu.bar(
            [x1], [cpu_lb_overall],
            width=width,
            yerr=[[cpu_lb_err_low], [cpu_lb_err_high]],
            capsize=3.5,
            error_kw={"elinewidth": 1.0, "ecolor": "black"},
            color=[c_time],
            edgecolor="black", linewidth=0.5,
            zorder=2,
        )
        cpu_title_sub = f"CMI Scheme ({cpu_data['reps_count']} Replicates)"
    else:
        ax_cpu.bar(
            [x1], [cpu_lb_overall],
            width=width,
            color=[c_time],
            edgecolor="black", linewidth=0.5,
            zorder=2,
        )
        cpu_title_sub = "CMI Scheme (4 Steady Steps)"

    _annotate_base(ax_cpu, x0, f"{cpu_lb_work:.3f}", 0.01)
    _annotate_base(ax_cpu, x1, f"{cpu_lb_overall:.3f}", 0.01)

    ax_cpu.set_xticks([x0, x1])
    ax_cpu.set_xticklabels([r"$\mathrm{LB}_{\mathrm{work}}$" + "\n(Structural)",
                            r"$\mathrm{LB}_{\mathrm{time}}$" + "\n(Measured)"], fontsize=8.5)
    ax_cpu.set_ylabel(r"Load Balance $\mathrm{LB} \in (0, 1]$", fontsize=7.5)
    ax_cpu.set_title("CPU Benchmark (48 Ranks, 8 DB Nodes)", fontsize=8.5, pad=4)
    ax_cpu.set_xlim(-0.6, 0.6)
    ax_cpu.set_ylim(0, 1.12)
    ax_cpu.set_yticks([0, 0.5, 1.0])
    ax_cpu.tick_params(axis="both", labelsize=8.0)

    # Panel 2: GPU CMI
    gpu_lb_work = 2.0 / 5.0        # 0.400
    gpu_lb_times = gpu_data["lb_times"]
    gpu_lb_overall = gpu_data["ctrl_median"] / gpu_data["nat_median"]  # 0.4139

    err_low = gpu_lb_overall - np.min(gpu_lb_times)
    err_high = np.max(gpu_lb_times) - gpu_lb_overall

    ax_gpu = axes[1]
    ax_gpu.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, zorder=1)
    ax_gpu.text(0.0, 0.985, "Ideal Balance (1.00)", ha="center", va="top", fontsize=7.0, color="gray")

    ax_gpu.bar(
        [x0], [gpu_lb_work],
        width=width,
        color=[c_work],
        edgecolor="black", linewidth=0.5,
        zorder=2,
    )
    ax_gpu.bar(
        [x1], [gpu_lb_overall],
        width=width,
        yerr=[[err_low], [err_high]],
        capsize=3.5,
        error_kw={"elinewidth": 1.0, "ecolor": "black"},
        color=[c_time],
        edgecolor="black", linewidth=0.5,
        zorder=2,
    )

    _annotate_base(ax_gpu, x0, f"{gpu_lb_work:.3f}", 0.01)
    _annotate_base(ax_gpu, x1, f"{gpu_lb_overall:.3f}", 0.01)

    ax_gpu.set_xticks([x0, x1])
    ax_gpu.set_xticklabels([r"$\mathrm{LB}_{\mathrm{work}}$" + "\n(Structural)",
                            r"$\mathrm{LB}_{\mathrm{time}}$" + "\n(Measured)"], fontsize=8.5)
    ax_gpu.set_ylabel("")
    ax_gpu.set_title("GPU Benchmark (48 Ranks, 24 GPUs)", fontsize=8.5, pad=4)
    ax_gpu.set_xlim(-0.6, 0.6)
    ax_gpu.set_ylim(0, 1.12)
    ax_gpu.set_yticks([0, 0.5, 1.0])
    ax_gpu.tick_params(axis="both", labelsize=8.0)

    ts.save(fig, output_dir / "cmi_lb_work_vs_time")
    plt.close(fig)
    print("[+] Saved cmi_lb_work_vs_time")


def main():
    gpu_data = get_gpu_replicate_data()
    cpu_data = get_cpu_replicate_data()
    out = Path(".")
    plot_cmi_overhead(gpu_data, cpu_data, out)
    plot_cmi_lb(gpu_data, cpu_data, out)


if __name__ == "__main__":
    main()
