"""
calculate_actual_imbalance.py
==============================

Calculates the ACTUAL Redis Cluster load imbalance for key naming schemes
such as `input_r_i` (where `r` is solver rank and `i` is input index per rank)
and compares it with the theoretical expected load imbalance.

Usage:
------
1. Single-run mode (positional or named args):
   python calculate_actual_imbalance.py 96 8 4
   python calculate_actual_imbalance.py -r 96 -n 8 -g 4 -i 1

2. Grid-search mode:
   python calculate_actual_imbalance.py -r 10..100..10 -n 8 -g 1,4 -o actual_results.csv
"""

import argparse
import math
import os
import sys

# Import theoretical calculation module from current directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calculate_imbalance import calculate_imbalance, parse_int_list, REDIS_HASH_SLOTS


def crc16(data: bytes) -> int:
    """
    Computes CRC16-XMODEM (CRC-16/CCITT-FALSE) as specified by Redis Cluster.
    CRC16("123456789") == 0x31C3 (12739).
    """
    crc = 0x0000
    for byte in data:
        crc ^= (byte << 8)
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc & 0xFFFF


def get_redis_slot_details(key: str):
    """
    Extracts Redis hash tag {...} if present and returns (raw_crc16, slot_in_0..16383).
    """
    s_key = key
    start = key.find('{')
    if start != -1:
        end = key.find('}', start + 1)
        if end != -1 and end > start + 1:
            s_key = key[start + 1:end]
    raw_hash = crc16(s_key.encode('utf-8'))
    slot = raw_hash % REDIS_HASH_SLOTS
    return raw_hash, slot


def get_redis_slot(key: str) -> int:
    """
    Extracts Redis hash tag {...} if present and returns hash slot in [0, 16383].
    """
    _, slot = get_redis_slot_details(key)
    return slot


def slot_to_node(slot: int, n: int, total_slots: int = REDIS_HASH_SLOTS) -> int:
    """
    Maps hash slot 0..(total_slots-1) to node index 0..(n-1) assuming even slot distribution.
    """
    b, a = divmod(total_slots, n)
    threshold = a * (b + 1)
    if slot < threshold:
        return slot // (b + 1)
    else:
        return a + (slot - threshold) // b


def format_key(key_format: str, r: int, i: int, key_prefix: str = None) -> str:
    """
    Formats a key string given a template format or prefix.
    Placeholders supported:
      {r} or {rank}   -> solver rank index r
      {i} or {input}  -> input index i
    """
    if key_prefix and (key_format is None or key_format == "input_{r}_{i}"):
        key_format = f"{key_prefix}{{r}}_{{i}}"
    elif key_format is None:
        key_format = "input_{r}_{i}"

    res = key_format
    if "{rank}" in res:
        res = res.replace("{rank}", str(r))
    if "{r}" in res:
        res = res.replace("{r}", str(r))
    if "{input}" in res:
        res = res.replace("{input}", str(i))
    if "{i}" in res:
        res = res.replace("{i}", str(i))
    return res


def calculate_actual_imbalance(n: int, ranks: int, g: int = 1, inputs_per_rank: int = 1, key_prefix: str = None, key_format: str = "input_{r}_{i}"):
    """
    Calculates actual request load per node and per GPU for custom key template `key_format`.
    Placeholders: {r}/{rank} for rank index, {i}/{input} for input index.
    """
    total_k = ranks * inputs_per_rank
    node_counts = [0] * n
    gpu_counts = [[0] * g for _ in range(n)]
    key_details = []

    actual_format = key_format if not key_prefix or key_format != "input_{r}_{i}" else f"{key_prefix}{{r}}_{{i}}"

    # Hash keys and map to node / GPU
    for r in range(ranks):
        gpu_idx = r % g
        for i in range(inputs_per_rank):
            key = format_key(key_format, r, i, key_prefix)
            raw_hash, slot = get_redis_slot_details(key)
            node_idx = slot_to_node(slot, n)

            node_counts[node_idx] += 1
            gpu_counts[node_idx][gpu_idx] += 1

            key_details.append({
                "rank": r,
                "input_idx": i,
                "key": key,
                "raw_hash": raw_hash,
                "slot": slot,
                "node": node_idx,
                "gpu": gpu_idx,
            })

    # Node-level actual metrics
    ideal_node = math.ceil(total_k / n)
    max_node_load = max(node_counts)
    actual_I_node = max_node_load / ideal_node if ideal_node > 0 else 1.0

    # Multi-GPU actual metrics
    stream_sizes = [math.ceil(total_k / g) if j < total_k % g else total_k // g for j in range(g)]
    ideal_gpu = math.ceil(max(stream_sizes) / n) if total_k > 0 else 0
    max_gpu_load = max(max(row) for row in gpu_counts) if g > 1 else max_node_load
    actual_I_gpu = max_gpu_load / ideal_gpu if ideal_gpu > 0 else 1.0

    # Theoretical multinomial expected metrics
    theo = calculate_imbalance(n, total_k, g)

    return {
        "ranks": ranks,
        "inputs_per_rank": inputs_per_rank,
        "total_k": total_k,
        "n": n,
        "g": g,
        "key_format": actual_format,
        "key_details": key_details,
        "node_counts": node_counts,
        "gpu_counts": gpu_counts,
        "ideal_node": ideal_node,
        "actual_M_node": max_node_load,
        "actual_I_node": actual_I_node,
        "theo_M_node": theo["exp_M_node"],
        "theo_I_node": theo["exp_I_node"],
        "ideal_gpu": ideal_gpu,
        "actual_M_gpu": max_gpu_load,
        "actual_I_gpu": actual_I_gpu,
        "theo_M_gpu": theo["exp_M_global"],
        "theo_I_gpu": theo["exp_I_global"],
    }


def print_report(res: dict, verbose: bool = False):
    """Prints a clear ASCII formatted summary of actual vs theoretical imbalance."""
    ranks = res["ranks"]
    inputs_per_rank = res["inputs_per_rank"]
    total_k = res["total_k"]
    n = res["n"]
    g = res["g"]
    key_fmt = res.get("key_format", "input_{r}_{i}")

    if verbose and "key_details" in res:
        print("=" * 84)
        print(" KEY MAPPING TABLE (Input Key -> CRC16 Hash -> Hash Slot -> Target Node / GPU)")
        print("=" * 84)
        print(f" {'Rank':<6} {'Input':<7} {'Key String':<16} {'CRC16 Hash':<16} {'Slot':<8} {'Target Node':<13} {'Target GPU':<10}")
        print("-" * 84)
        for item in res["key_details"]:
            hash_str = f"0x{item['raw_hash']:04x} ({item['raw_hash']})"
            gpu_str = f"GPU {item['gpu']}" if g > 1 else "N/A"
            print(f" {item['rank']:<6} {item['input_idx']:<7} {item['key']:<16} {hash_str:<16} {item['slot']:<8} Node {item['node']:<8} {gpu_str:<10}")
        print("=" * 84)
        print()

    print("=" * 68)
    print(f" ACTUAL VS THEORETICAL LOAD IMBALANCE REPORT")
    print(f" Scheme: {key_fmt} | Ranks={ranks} | Inputs/rank={inputs_per_rank} (k={total_k}) | Nodes={n} | GPUs/node={g}")
    print("=" * 68)

    overhead_act_node = (res['actual_I_node'] - 1) * 100
    overhead_theo_node = (res['theo_I_node'] - 1) * 100
    lb_act_node = 1.0 / res['actual_I_node'] if res['actual_I_node'] > 0 else 1.0
    lb_theo_node = 1.0 / res['theo_I_node'] if res['theo_I_node'] > 0 else 1.0

    print("\n--- 1. Node-Level Load Metrics ---")
    print(f" Node Count Vector          : {res['node_counts']}")
    print(f" Ideal Peak Load (L_ideal)  : {res['ideal_node']} requests/node")
    print(f" Actual Peak Load (M_act)   : {res['actual_M_node']} requests")
    print(f" Actual Imbalance Factor    : {res['actual_I_node']:.6f} (I_act, +{overhead_act_node:.2f}% overhead)")
    print(f" Actual Load Balance LB     : {lb_act_node:.6f} (fractional imbalance 1-LB = {1.0 - lb_act_node:.6f})")
    print(f" Expected Peak Load (E[M])  : {res['theo_M_node']:.6f} requests")
    print(f" Expected Imbalance Factor  : {res['theo_I_node']:.6f} (E[I], +{overhead_theo_node:.2f}% overhead)")
    print(f" Expected Load Balance LB   : {lb_theo_node:.6f} (fractional imbalance 1-LB = {1.0 - lb_theo_node:.6f})")

    if g > 1:
        overhead_act_gpu = (res['actual_I_gpu'] - 1) * 100
        overhead_theo_gpu = (res['theo_I_gpu'] - 1) * 100
        lb_act_gpu = 1.0 / res['actual_I_gpu'] if res['actual_I_gpu'] > 0 else 1.0
        lb_theo_gpu = 1.0 / res['theo_I_gpu'] if res['theo_I_gpu'] > 0 else 1.0

        print("\n--- 2. GPU-Level Multi-GPU Load Metrics ---")
        print(" GPU Load Matrix (Nodes x GPUs):")
        for idx, row in enumerate(res["gpu_counts"]):
            print(f"   Node {idx}: {row}")
        print(f" Ideal Peak GPU Load        : {res['ideal_gpu']} requests/GPU")
        print(f" Actual Peak GPU Load       : {res['actual_M_gpu']} requests")
        print(f" Actual GPU Imbalance Factor: {res['actual_I_gpu']:.6f} (I_act,gpu, +{overhead_act_gpu:.2f}% overhead)")
        print(f" Actual GPU Load Balance LB : {lb_act_gpu:.6f} (fractional imbalance 1-LB = {1.0 - lb_act_gpu:.6f})")
        print(f" Expected Peak GPU Load     : {res['theo_M_gpu']:.6f} requests")
        print(f" Expected GPU Imbalance Fac : {res['theo_I_gpu']:.6f} (E[I_gpu], +{overhead_theo_gpu:.2f}% overhead)")
        print(f" Expected GPU Load Balance  : {lb_theo_gpu:.6f} (fractional imbalance 1-LB = {1.0 - lb_theo_gpu:.6f})")

    print("=" * 68)


def run_grid(nodes_list, ranks_list, gpus_list, inputs_per_rank=1, output_file=None, max_only=False, verbose=False, key_prefix=None, key_format="input_{r}_{i}"):
    """Evaluates actual vs theoretical imbalance across a grid of parameter combinations."""
    rows = [
        ("n", "ranks", "inputs_per_rank", "k", "g",
         "ideal_node", "actual_M_node", "actual_I_node", "theo_M_node", "theo_I_node",
         "ideal_gpu", "actual_M_gpu", "actual_I_gpu", "theo_M_gpu", "theo_I_gpu")
    ]
    max_res = None
    max_imbalance = -1.0
    total_combos = 0

    if not max_only:
        print("n,ranks,k,g,ideal_node,actual_M_node,actual_I_node,theo_M_node,theo_I_node,actual_M_gpu,actual_I_gpu,theo_M_gpu,theo_I_gpu")

    for n in nodes_list:
        for r in ranks_list:
            for g in gpus_list:
                total_combos += 1
                res = calculate_actual_imbalance(n, r, g, inputs_per_rank, key_prefix=key_prefix, key_format=key_format)
                imb = res["actual_I_gpu"] if g > 1 else res["actual_I_node"]

                if imb > max_imbalance:
                    max_imbalance = imb
                    max_res = res

                if not max_only:
                    row_str = (
                        f"{n},{r},{res['total_k']},{g},"
                        f"{res['ideal_node']},{res['actual_M_node']},{res['actual_I_node']:.6f},"
                        f"{res['theo_M_node']:.6f},{res['theo_I_node']:.6f},"
                        f"{res['actual_M_gpu']},{res['actual_I_gpu']:.6f},"
                        f"{res['theo_M_gpu']:.6f},{res['theo_I_gpu']:.6f}"
                    )
                    print(row_str)
                    rows.append((
                        n, r, inputs_per_rank, res['total_k'], g,
                        res['ideal_node'], res['actual_M_node'], f"{res['actual_I_node']:.6f}",
                        f"{res['theo_M_node']:.6f}", f"{res['theo_I_node']:.6f}",
                        res['ideal_gpu'], res['actual_M_gpu'], f"{res['actual_I_gpu']:.6f}",
                        f"{res['theo_M_gpu']:.6f}", f"{res['theo_I_gpu']:.6f}"
                    ))

    if max_only and max_res is not None:
        best_n, best_r, best_g = max_res["n"], max_res["ranks"], max_res["g"]
        print("=" * 68)
        print(" MAXIMUM ACTUAL LOAD IMBALANCE FACTOR IN GRID SEARCH (--max)")
        print(f" Grid Evaluated : {len(nodes_list)} nodes x {len(ranks_list)} ranks x {len(gpus_list)} GPUs ({total_combos} combos)")
        print(f" Highest Combo  : n={best_n} nodes | ranks={best_r} | g={best_g} GPUs/node")
        print(f" Highest Actual Imbalance Factor: {max_imbalance:.6f} (+{(max_imbalance-1)*100:.2f}% overhead)")
        print("=" * 68)
        print()
        print_report(max_res, verbose=verbose)

        if output_file:
            max_row = [
                ("n", "ranks", "inputs_per_rank", "k", "g",
                 "ideal_node", "actual_M_node", "actual_I_node", "theo_M_node", "theo_I_node",
                 "ideal_gpu", "actual_M_gpu", "actual_I_gpu", "theo_M_gpu", "theo_I_gpu"),
                (best_n, best_r, inputs_per_rank, max_res['total_k'], best_g,
                 max_res['ideal_node'], max_res['actual_M_node'], f"{max_res['actual_I_node']:.6f}",
                 f"{max_res['theo_M_node']:.6f}", f"{max_res['theo_I_node']:.6f}",
                 max_res['ideal_gpu'], max_res['actual_M_gpu'], f"{max_res['actual_I_gpu']:.6f}",
                 f"{max_res['theo_M_gpu']:.6f}", f"{max_res['theo_I_gpu']:.6f}")
            ]
            with open(output_file, 'w') as f:
                for r in max_row:
                    f.write(",".join(str(val) for val in r) + "\n")
            print(f"\n[+] Maximum configuration written to: {output_file}")
        return

    if output_file:
        with open(output_file, 'w') as f:
            for r in rows:
                f.write(",".join(str(val) for val in r) + "\n")
        print(f"\n[+] Grid results written to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Calculate actual CRC16 load imbalance for custom key templates (e.g. `input_{r}_{i}`) and compare with theoretical expectation."
    )
    parser.add_argument("pos_nodes", type=str, nargs="?", default=None, help="ML nodes count n (default 8)")
    parser.add_argument("pos_ranks", type=str, nargs="?", default=None, help="Solver ranks count k/r (default 96)")
    parser.add_argument("pos_gpus", type=str, nargs="?", default=None, help="GPUs per node g (default 1)")
    parser.add_argument("pos_inputs", type=int, nargs="?", default=None, help="Inputs per rank i (default 1)")

    parser.add_argument("-n", "--nodes", type=str, default=None, help="Nodes count or range (e.g. 8, 1..8, 0-10, (0,10,2))")
    parser.add_argument("-r", "-k", "--ranks", "--inputs", type=str, default=None, help="Ranks/inputs count or range (e.g. 96, 10..100..10, (10,100,10))")
    parser.add_argument("-g", "--gpus", type=str, default=None, help="GPUs count or list (e.g. 1 or 1,4)")
    parser.add_argument("-i", "--inputs-per-rank", type=int, default=1, help="Inputs per rank (default 1)")
    parser.add_argument("--key-format", "--format", "--key-pattern", type=str, default="input_{r}_{i}", help="Custom key format template string. Placeholders: {r}/{rank} and {i}/{input}. Default: 'input_{r}_{i}'")
    parser.add_argument("--prefix", type=str, default=None, help="Key prefix scheme (e.g. 'input_' or 'tensor_')")
    parser.add_argument("--grid", action="store_true", help="Run in grid-evaluation mode and output CSV")
    parser.add_argument("--max", action="store_true", help="Find and display only the combination from grid search with highest actual load imbalance")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print key mapping table (string -> hash -> slot -> node/gpu)")
    parser.add_argument("-o", "--output", type=str, default=None, help="CSV output file path for grid results")

    args = parser.parse_args()

    # Determine execution mode
    nodes_val = args.nodes or (args.pos_nodes if args.pos_nodes is not None else "8")
    ranks_val = args.ranks or (args.pos_ranks if args.pos_ranks is not None else "96")
    gpus_val = args.gpus or (args.pos_gpus if args.pos_gpus is not None else "1")
    inputs_per_rank = args.pos_inputs if args.pos_inputs is not None else args.inputs_per_rank

    nodes_list = parse_int_list(nodes_val)
    ranks_list = parse_int_list(ranks_val)
    gpus_list = parse_int_list(gpus_val)

    is_grid = (
        args.grid
        or args.max
        or args.output is not None
        or len(nodes_list) > 1
        or len(ranks_list) > 1
        or len(gpus_list) > 1
    )

    if not is_grid:
        # Single configuration run
        res = calculate_actual_imbalance(nodes_list[0], ranks_list[0], gpus_list[0], inputs_per_rank, key_prefix=args.prefix, key_format=args.key_format)
        print_report(res, verbose=args.verbose)
    else:
        # Grid evaluation run
        run_grid(nodes_list, ranks_list, gpus_list, inputs_per_rank, args.output, max_only=args.max, verbose=args.verbose, key_prefix=args.prefix, key_format=args.key_format)


if __name__ == "__main__":
    main()
