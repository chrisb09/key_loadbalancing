# Terrain Solver Key-Placement Benchmark Findings

This document records the completed terrain-solver experiments that compare
ordinary SmartRedis first-input keys against deterministic Redis hash tags. The
tagged runs are the control: `{tag}.key` forces the applicable first input into
a selected Redis hash-slot range and produces an ideal rank-to-shard/device
distribution.

The accompanying [notebook](benchmark_findings.ipynb) reproduces the plots and
writes `benchmark_overhead_comparison.png` and `benchmark_timings.png`.

## Key Routing

SmartRedis Cluster selects the execution shard from the first model input. The
two terrain-solver coupling paths therefore have different untagged key
families:

| Terrain Solver Coupling | First-input schema |
|---|---|
| Direct SmartSim | `water_tile_{r}_0` |
| CPP-ML-Interface (CMI) SmartSim | `input_{r}_0` |

`r` is the MPI rank. The experiment dimensions and `ML_BATCH_SIZE=50000` were
chosen so every rank issues one request in an ML step. This is essential: if a
rank creates multiple chunks, chunk IDs change the key family and the
deterministic placement calculation must include every chunk key.

The opt-in `SMARTSIM_BALANCED_KEYS=1` implementation calculates Redis
CRC-16/XMODEM tags and selects

```text
shard = (rank / gpus_per_node) % ml_nodes
```

with one CPU stream when `gpus_per_node` is zero. It prefixes every related
input, output, and direct-mode terrain pre-upload key with the selected tag.
The feature is disabled by default.

## Configuration Selection Rationale

The benchmark configuration of **48 solver ranks** and **6 database nodes (4 GPUs/node, 24 GPUs total)** was chosen based on three key requirements:

1. **Realistic 2D Spatial Domain Decomposition**:
   A standard 16:9 high-resolution domain (`1920x1080`) decomposes cleanly into an **8 × 6 spatial rank grid**, giving each solver rank an equal sub-domain of `240 × 180` grid cells. Arbitrary rank counts with higher isolated peak ratios (such as 28 ranks) cannot divide standard 16:9 domain resolutions into square/even 2D subdomains.

2. **Unified Testbed for Both Key Schemas**:
   The highest theoretical load imbalance factor varies by key naming scheme:
   - For `water_tile_{r}_0` (Direct SmartSim), `n=6, r=48, g=4` yields an ideal GPU load of 2 requests and an actual peak of 4 requests $\rightarrow$ **load imbalance factor $I=2.00$ (+100.0% deterministic GPU bottleneck overhead)**.
   - For `input_{r}_0` (CMI SmartSim), `n=6, r=48, g=4` yields an ideal GPU load of 2 requests and an actual peak of 5 requests $\rightarrow$ **load imbalance factor $I=2.50$ (+150.0% deterministic GPU bottleneck overhead)**.
   
   Selecting `n=6, r=48` allowed testing both coupling interfaces simultaneously under a single, highly realistic cluster topology.

3. **High Workload per GPU & Statistical Stability**:
   With $48 / 24 = 2$ requests per GPU ideally, integer request counts (4 vs 2 for Direct; 5 vs 2 for CMI) create large, non-trivial load differences without relying on single-request corner cases ($1 \rightarrow 4$).

## 10-Replicate GPU Benchmark Results (1920x1080 Resolution)

All 40/40 jobs in the 10-replicate GPU benchmark suite were completed on a `1920x1080` domain with 48 solver ranks (`8x6` grid) and 6 DB nodes (4 GPUs/node, 24 GPUs total). Each run consisted of 10 simulation steps (steps 4, 6, 8, 10 yield 4 steady-state ML samples per run, giving 40 steady ML step samples per condition across replicates).

Per-run medians were calculated across the steady ML steps, and overall medians, means, and standard deviations were computed across the 10 replicates for each condition:

| Terrain Solver Coupling | Input schema | Configuration | Random-key expected factor $\mathbb{E}[I]$ (overhead) | Deterministic factor $I_{\text{pat}}$ (overhead) | Control median (using `{...}` prefixes) | Natural median (no hash manipulation) | Measured runtime overhead |
|---|---|---|---:|---:|---:|---:|---:|
| GPU direct SmartSim | `water_tile_{r}_0` | 6 ML nodes, 48 ranks, 4 GPUs/node | 2.41 (+141.0%) | 2.00 (+100.0%) | 1632.21 ms ($\sigma=141.4$ ms) | 3167.15 ms ($\sigma=6.4$ ms) | **94.04%** |
| GPU CMI SmartSim | `input_{r}_0` | 6 ML nodes, 48 ranks, 4 GPUs/node | 2.41 (+141.0%) | 2.50 (+150.0%) | 1641.97 ms ($\sigma=134.1$ ms) | 3967.10 ms ($\sigma=23.1$ ms) | **141.61%** |

### Key Observations:
1. **Direct SmartSim**: Measured overhead of **94.04%** matches the theoretical **100.0%** deterministic bottleneck overhead ($I_{\text{pat}}=2.00$ vs ideal $1.00$) remarkably closely.
2. **CMI SmartSim**: Measured overhead of **141.61%** matches the theoretical **150.0%** deterministic bottleneck overhead ($I_{\text{pat}}=2.50$ vs ideal $1.00$) remarkably closely.
3. The deterministic hash-tag control (`SMARTSIM_BALANCED_KEYS=1`) eliminated key load imbalance in both cases (restoring $I=1.00$), reducing steady ML inference step latency from ~3.17s to ~1.63s for Direct SmartSim, and from ~3.97s to ~1.64s for CMI SmartSim.

## CPU Key-Placement Benchmark Results (192x108 Resolution, 48 Ranks, 8 CPU DB Nodes)

A CPU-only analog of the GPU benchmark (`submit_key_balancing_max_cpu.sh`)
compares tagged control against natural first-input keys on 48 solver ranks
(8x6 grid, 192x108 domain) across 8 database nodes with 24 CPU cores each
(single CPU stream, no GPUs), for Direct SmartSim and CMI SmartSim.

Under this topology the ideal node load is `ceil(48/8) = 6` requests per step.
The deterministic key pattern places a peak of 11 requests on the busiest
nodes for both schemas, giving a deterministic load imbalance factor of `11/6 = 1.833`
(+83.3% overhead over ideal). The random-key expectation is `E[I] = 1.615` (+61.5% overhead
over ideal).

| Terrain Solver Coupling | Input schema | Configuration | Random-key expected factor $\mathbb{E}[I]$ (overhead) | Deterministic factor $I_{\text{pat}}$ (overhead) | Control median (`{...}`) | Natural median | Measured runtime overhead |
|---|---|---|---:|---:|---:|---:|---:|
| CPU direct SmartSim | `water_tile_{r}_0` | 8 ML nodes, 48 ranks, 24 cores/node | 1.62 (+61.5%) | 1.83 (+83.3%) | 3350.01 ms | 3854.55 ms | **15.06%** |
| CPU CMI SmartSim | `input_{r}_0` | 8 ML nodes, 48 ranks, 24 cores/node | 1.62 (+61.5%) | 1.83 (+83.3%) | 2996.83 ms | 3978.37 ms | **32.75%** |

### Key Observations:
1. Unlike the GPU runs, the measured CPU runtime overhead (15.1% direct, 32.8%
   CMI) is well below the deterministic key-pattern request overhead (+83.3%),
   indicating the request-count imbalance does not translate one-to-one into
   runtime on the CPU backend.
2. The tagged control still shortens steady ML step latency in both cases
   (3854.55 -> 3350.01 ms direct; 3978.37 -> 2996.83 ms CMI).

## 96-Core Exclusive CPU ML Scaling & Threading Strategy Comparison (96 Ranks, 1440x960 Resolution, 3 Replicates)

All 57/57 jobs in the 3-replicate 96-core exclusive CPU benchmark suite were completed with 96 solver ranks (`12x8` grid on `1440x960` domain) across 1 to 8 CPU database nodes (96 physical CPU cores/node, `--exclusive`), comparing three threading strategies under perfect hash-tag key balancing (`SMARTSIM_BALANCED_KEYS=1`):

1. **Dynamic Balanced Strategy**: $\text{TPQ} = \lfloor 96 / N_{\text{nodes}} \rfloor$, $I = \lceil 96 / \text{TPQ} \rceil$
2. **TPQ-Only Strategy**: Fixed $\text{TPQ} = 96, I = 1$
3. **Intra-Only Strategy**: Fixed $\text{TPQ} = 1, I = 96$

| DB Nodes | Dynamic Balanced (`TPQ*I=96`) | TPQ-Only (`TPQ=96, I=1`) | Intra-Only (`TPQ=1, I=96`) | Dynamic Speedup vs 1N |
|---:|---:|---:|---:|---:|
| 1 | 116.28 s ($\sigma=3.10$ s) | 116.28 s ($\sigma=3.10$ s) | 116.28 s ($\sigma=3.10$ s) | **1.00x** |
| 3 | **42.12 s ($\sigma=0.98$ s, 2.76x)** | 92.00 s ($\sigma=0.19$ s, 1.26x) | 81.56 s ($\sigma=0.95$ s, 1.43x) | **2.76x** |
| 4 | **32.31 s ($\sigma=0.51$ s, 3.60x)** | 91.31 s ($\sigma=1.55$ s, 1.27x) | 61.09 s ($\sigma=2.77$ s, 1.90x) | **3.60x** |
| 5 | **35.73 s ($\sigma=0.30$ s, 3.25x)** | 90.87 s ($\sigma=1.29$ s, 1.28x) | 50.61 s ($\sigma=0.42$ s, 2.30x) | **3.25x** |
| 6 | **20.42 s ($\sigma=0.18$ s, 5.70x)** | 90.37 s ($\sigma=0.14$ s, 1.29x) | 40.80 s ($\sigma=0.61$ s, 2.85x) | **5.70x** |
| 7 | **27.65 s ($\sigma=0.20$ s, 4.21x)** | 90.34 s ($\sigma=0.06$ s, 1.29x) | 35.73 s ($\sigma=0.85$ s, 3.25x) | **4.21x** |
| 8 | **16.87 s ($\sigma=0.04$ s, 6.89x)** | 90.28 s ($\sigma=0.15$ s, 1.29x) | 30.27 s ($\sigma=0.85$ s, 3.84x) | **6.89x** |

### Key Hardware & Threading Insights:
1. **TPQ-Only Bottleneck (`TPQ=96, I=1`)**:
   - Fixed $\text{TPQ}=96$ allocates 96 worker queues per node. When 96 requests are distributed across 8 DB nodes (only 12 requests/node), 84 worker queue threads per node remain idle, forcing each request to run single-threaded. Performance remains flat at **~90.3s** (**only 1.29x max speedup**).
2. **Intra-Only Suboptimality (`TPQ=1, I=96`)**:
   - Fixed $\text{TPQ}=1$ forces all requests on a node to execute sequentially through 1 queue. While PyTorch uses 96 intra-op threads for each request, intra-op matrix parallelization suffers from thread synchronization overhead and diminishing returns on small tensors, capping speedup at **3.84x (30.27s)** on 8 nodes.
3. **Dynamic Balanced Superiority**:
   - Matching $\text{TPQ}$ to the fewer per-node requests ($\text{TPQ}=12$) while scaling intra-op parallelism ($I=8$) achieves **16.87s (6.89x speedup)** on 8 nodes—outperforming TPQ-only by **$5.35\times$** and Intra-only by **$1.80\times$**.

## Scheduler & Replicate Records

The 40 GPU replicate jobs, CPU replicate jobs, and 57 96-core CPU scaling jobs were submitted as chained dependency sequences to ensure zero port-binding collisions (`port 6780`) across compute nodes.

Job manifests and log locations are tracked in:
- `gpu_replicates_jobs.txt`
- `cpu_replicates_jobs.txt`
- `cpu_scaling_jobs.txt`
- `cpu_tpq_scaling_jobs.txt`
- `cpu_96core_suite_manifest.csv`
- `analyze_replicates.py`

## Reproduction Commands

To re-run analysis on the 10-replicate GPU benchmark dataset:

```bash
python3 analyze_replicates.py --job-list gpu_replicates_jobs.txt
```

To re-run analysis on the 96-core exclusive CPU ML scaling suite:

```bash
python3 analyze_replicates.py --job-list cpu_96core_suite_manifest.csv
```

To regenerate the notebook plots:

```bash
MPLBACKEND=Agg python3 -c "import json; notebook=json.load(open('benchmark_findings.ipynb')); namespace={'__name__':'__main__'}; [exec(''.join(cell['source']), namespace) for cell in notebook['cells'] if cell['cell_type']=='code']"
```
