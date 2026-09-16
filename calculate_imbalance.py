"""
calculate_imbalance.py
======================

Exact Redis Cluster routing-load imbalance calculator.

MODEL
-----
Redis Cluster has S = 16384 hash slots. If the slots are assigned as evenly as
possible across n primary nodes, write

    S = q*n + r,  where q = floor(S/n) and r = S mod n.

Then r nodes own q+1 slots and n-r nodes own q slots. Under the assumption that
CRC16 is approximately uniform on the application's first-input keys, the node
probabilities are therefore

    p_high = (q+1)/S  for r nodes,
    p_low  = q/S      for n-r nodes.

Only when r = 0 do all nodes have probability exactly 1/n.

For k independent requests, the node occupancy vector is multinomial. We
evaluate the exact CDF of its maximum through Poissonization. Let independent

    Y_i ~ Poisson(k*p_i).

Conditioned on sum_i Y_i = k, their joint distribution is exactly

    Multinomial(k; p_0, ..., p_{n-1}).

For a balanced integer slot assignment there are at most two distinct Poisson
means, so

    P(M <= m)
      = [x^k] P_low,m(x)^(n-r) P_high,m(x)^r
        / P(Poisson(k) = k),

where P_group,m is the Poisson-PMF polynomial truncated at degree m.

The polynomial powers are evaluated by exponentiation by squaring and all
products are truncated at degree k.

MULTI-GPU MODEL
---------------
For an oblivious modulo GPU assignment, request q targets GPU q mod g. The
stream sizes are therefore either floor(k/g) or ceil(k/g); no requests are
discarded when k is not divisible by g. The global bottleneck CDF is the
product of the CDFs of the individual stream maxima.

The script assumes the Redis hash slot is approximately independent of the
request index modulo g.
"""

import argparse
import ctypes
import functools
import math
import os
import tempfile

REDIS_HASH_SLOTS = 1 << 14

_c_lib = None
_c_lib_attempted = False


def balanced_slot_groups(n, total_slots=REDIS_HASH_SLOTS):
    """
    Return the two probability groups induced by the most-even integer slot
    assignment.

    Returns a dictionary with:
      low_slots, high_slots
      low_nodes, high_nodes
      p_low, p_high

    If total_slots is divisible by n, high_nodes is zero and p_low == 1/n.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if total_slots < 1:
        raise ValueError("total_slots must be at least 1")

    low_slots, high_nodes = divmod(total_slots, n)
    low_nodes = n - high_nodes
    high_slots = low_slots + 1

    return {
        "total_slots": total_slots,
        "low_slots": low_slots,
        "high_slots": high_slots,
        "low_nodes": low_nodes,
        "high_nodes": high_nodes,
        "p_low": low_slots / total_slots,
        "p_high": high_slots / total_slots,
    }


def get_c_backend():
    """
    Compile and load a small C backend for the two-group polynomial products.
    Returns the library on success, otherwise None and the Python fallback is
    used.
    """
    global _c_lib, _c_lib_attempted

    if _c_lib_attempted:
        return _c_lib

    _c_lib_attempted = True

    try:
        uid = os.getuid()
    except AttributeError:
        uid = 0

    # Version the file name so an older cached shared object is never reused.
    stem = f"libpoly_imbalance_slots_v2_{uid}"
    c_so_path = os.path.join(tempfile.gettempdir(), stem + ".so")
    c_code_path = os.path.join(tempfile.gettempdir(), stem + ".c")

    c_src = r"""
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void poly_mul_c(
    const double* restrict p1,
    int len1,
    const double* restrict p2,
    int len2,
    double* restrict res,
    int max_degree
) {
    int res_len = max_degree + 1;
    memset(res, 0, (size_t)res_len * sizeof(double));

    for (int i = 0; i < len1; i++) {
        double c1 = p1[i];
        if (c1 == 0.0) continue;

        int limit = max_degree - i + 1;
        if (limit > len2) limit = len2;

        double* restrict res_ptr = res + i;
        for (int j = 0; j < limit; j++) {
            res_ptr[j] += c1 * p2[j];
        }
    }
}

static void poly_pow_c(
    const double* poly,
    int poly_len,
    int exponent,
    int max_degree,
    double* result
) {
    int full_len = max_degree + 1;

    double* base = (double*)calloc((size_t)full_len, sizeof(double));
    double* temp = (double*)calloc((size_t)full_len, sizeof(double));

    memset(result, 0, (size_t)full_len * sizeof(double));
    result[0] = 1.0;

    if (base == NULL || temp == NULL) {
        free(base);
        free(temp);
        return;
    }

    int copy_len = poly_len < full_len ? poly_len : full_len;
    memcpy(base, poly, (size_t)copy_len * sizeof(double));

    int curr_base_len = copy_len;
    int curr_res_len = 1;

    while (exponent > 0) {
        if (exponent & 1) {
            poly_mul_c(
                result, curr_res_len,
                base, curr_base_len,
                temp, max_degree
            );

            curr_res_len = curr_res_len + curr_base_len - 1;
            if (curr_res_len > full_len) curr_res_len = full_len;
            memcpy(result, temp, (size_t)curr_res_len * sizeof(double));
        }

        exponent >>= 1;
        if (exponent > 0) {
            poly_mul_c(
                base, curr_base_len,
                base, curr_base_len,
                temp, max_degree
            );

            curr_base_len = curr_base_len + curr_base_len - 1;
            if (curr_base_len > full_len) curr_base_len = full_len;
            memcpy(base, temp, (size_t)curr_base_len * sizeof(double));
        }
    }

    free(base);
    free(temp);
}

void compute_cum_probabilities_two_group_c(
    int low_nodes,
    int high_nodes,
    int k,
    int ideal_min,
    const double* p_low,
    const double* p_high,
    double prob_k,
    double* out_probs
) {
    int full_len = k + 1;

    double* low_pow = (double*)malloc((size_t)full_len * sizeof(double));
    double* high_pow = (double*)malloc((size_t)full_len * sizeof(double));
    double* product = (double*)malloc((size_t)full_len * sizeof(double));

    if (low_pow == NULL || high_pow == NULL || product == NULL) {
        free(low_pow);
        free(high_pow);
        free(product);
        return;
    }

    for (int m = ideal_min; m < k; m++) {
        poly_pow_c(p_low, m + 1, low_nodes, k, low_pow);
        poly_pow_c(p_high, m + 1, high_nodes, k, high_pow);

        poly_mul_c(
            low_pow, full_len,
            high_pow, full_len,
            product, k
        );

        double pm = product[k] / prob_k;
        if (pm > 1.0) pm = 1.0;
        if (pm < 0.0) pm = 0.0;
        out_probs[m - ideal_min] = pm;
    }

    free(low_pow);
    free(high_pow);
    free(product);
}
"""

    try:
        if not os.path.exists(c_so_path):
            with open(c_code_path, "w", encoding="utf-8") as f:
                f.write(c_src)

            cmd = (
                f"gcc -O3 -ffast-math -shared -fPIC "
                f"'{c_code_path}' -o '{c_so_path}' 2>/dev/null"
            )
            if os.system(cmd) != 0:
                return None

        lib = ctypes.CDLL(c_so_path)
        lib.compute_cum_probabilities_two_group_c.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.compute_cum_probabilities_two_group_c.restype = None

        _c_lib = lib
        return _c_lib
    except Exception:
        return None


def parse_int_list(val):
    """
    Parse an integer, string, or range specification into a sorted list of
    unique integers.

    Supported formats:
      8 or "8"       -> [8]
      "1,2,4,8"      -> [1, 2, 4, 8]
      "1..8"         -> [1, ..., 8]
      "1-8"          -> [1, ..., 8]
      "10:50:10"     -> [10, 20, 30, 40, 50]
      ["1", "2", "4"] -> [1, 2, 4]
    """
    if val is None:
        return []

    if isinstance(val, list):
        result = []
        for item in val:
            result.extend(parse_int_list(item))
        return sorted(dict.fromkeys(result))

    if isinstance(val, int):
        return [val]

    val_str = str(val).strip()

    # Handle (start, end, step) or (start, end) tuple syntax
    if val_str.startswith("(") and val_str.endswith(")"):
        inner = val_str[1:-1].strip()
        parts = [int(p.strip()) for p in inner.split(",") if p.strip()]
        if len(parts) == 2:
            return list(range(parts[0], parts[1] + 1))
        if len(parts) == 3:
            return list(range(parts[0], parts[1] + 1, parts[2]))

    if "," in val_str:
        result = []
        for part in val_str.split(","):
            result.extend(parse_int_list(part.strip()))
        return sorted(dict.fromkeys(result))

    if ".." in val_str:
        parts = [int(p) for p in val_str.split("..")]
        if len(parts) == 2:
            return list(range(parts[0], parts[1] + 1))
        if len(parts) == 3:
            return list(range(parts[0], parts[1] + 1, parts[2]))

    if ":" in val_str:
        parts = [int(p) for p in val_str.split(":")]
        if len(parts) == 2:
            return list(range(parts[0], parts[1] + 1))
        if len(parts) == 3:
            return list(range(parts[0], parts[1] + 1, parts[2]))

    if "-" in val_str and not val_str.startswith("-"):
        parts = [int(p) for p in val_str.split("-")]
        if len(parts) == 2:
            return list(range(parts[0], parts[1] + 1))
        if len(parts) == 3:
            return list(range(parts[0], parts[1] + 1, parts[2]))

    return [int(val_str)]


def poly_mul(p1, p2, max_degree):
    """Multiply two polynomials and truncate above max_degree."""
    len1 = len(p1)
    len2 = len(p2)
    result_len = min(max_degree + 1, len1 + len2 - 1)
    result = [0.0] * result_len

    for i, c1 in enumerate(p1):
        if c1 == 0.0:
            continue

        limit = min(len2, max_degree - i + 1)
        for j in range(limit):
            c2 = p2[j]
            if c2 != 0.0:
                result[i + j] += c1 * c2

    return result


def poly_pow(poly, exponent, max_degree):
    """Raise a polynomial to an integer power using exponentiation by squaring."""
    result = [1.0]
    base = poly[: max_degree + 1]

    while exponent > 0:
        if exponent & 1:
            result = poly_mul(result, base, max_degree)

        exponent >>= 1
        if exponent > 0:
            base = poly_mul(base, base, max_degree)

    return result


def poisson_pmf_array(mean, max_j):
    """
    Return P(Poisson(mean)=j) for j=0..max_j.

    Values are computed from log probabilities. The mean-zero case is handled
    explicitly because log(0) is undefined.
    """
    probabilities = [0.0] * (max_j + 1)

    if mean == 0.0:
        probabilities[0] = 1.0
        return probabilities

    log_mean = math.log(mean)

    for j in range(max_j + 1):
        log_pj = -mean + j * log_mean - math.lgamma(j + 1)
        probabilities[j] = math.exp(log_pj) if log_pj > -745.0 else 0.0

    return probabilities


@functools.lru_cache(maxsize=None)
def compute_cum_probabilities(n, k):
    """
    Compute P(M(k,n) <= m) for m in [ceil(k/n), k-1], using the
    most-even assignment of Redis's 16384 slots to n nodes.

    Returns:
      ideal_min: ceil(k/n)
      prob_m_less_eq: dict mapping m to P(M <= m)
      slot_layout: result of balanced_slot_groups(n)
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if k < 0:
        raise ValueError("k must be non-negative")

    ideal_min = math.ceil(k / n)
    layout = balanced_slot_groups(n)

    if k == 0:
        return ideal_min, {}, layout

    if n == 1:
        return ideal_min, {}, layout

    # Denominator:
    # P(Poisson(k)=k) = exp(-k) * k^k / k!
    log_prob_k = -k + k * math.log(k) - math.lgamma(k + 1)
    prob_k = math.exp(log_prob_k)

    mean_low = k * layout["p_low"]
    mean_high = k * layout["p_high"]

    p_low = poisson_pmf_array(mean_low, k)
    p_high = poisson_pmf_array(mean_high, k)

    probabilities = {}
    c_lib = get_c_backend()

    if c_lib is not None:
        p_low_arr = (ctypes.c_double * (k + 1))(*p_low)
        p_high_arr = (ctypes.c_double * (k + 1))(*p_high)

        num_m = k - ideal_min
        out_arr = (ctypes.c_double * num_m)()

        c_lib.compute_cum_probabilities_two_group_c(
            layout["low_nodes"],
            layout["high_nodes"],
            k,
            ideal_min,
            p_low_arr,
            p_high_arr,
            prob_k,
            out_arr,
        )

        for idx, m in enumerate(range(ideal_min, k)):
            probabilities[m] = out_arr[idx]
    else:
        for m in range(ideal_min, k):
            low_power = poly_pow(
                p_low[: m + 1],
                layout["low_nodes"],
                k,
            )
            high_power = poly_pow(
                p_high[: m + 1],
                layout["high_nodes"],
                k,
            )
            product = poly_mul(low_power, high_power, k)
            coeff_k = product[k] if k < len(product) else 0.0
            probabilities[m] = min(1.0, max(0.0, coeff_k / prob_k))

    return ideal_min, probabilities, layout


def cdf_at(m, stream_k, ideal_min, probabilities):
    """Evaluate a stored maximum-load CDF outside and inside its stored range."""
    if stream_k == 0:
        return 1.0
    if m < ideal_min:
        return 0.0
    if m >= stream_k:
        return 1.0
    return probabilities[m]


def expected_maximum(n, k):
    """Return E[M(k,n)] under the balanced integer Redis-slot assignment."""
    if k == 0:
        return 0.0

    if n == 1:
        return float(k)

    ideal_min, probabilities, _ = compute_cum_probabilities(n, k)
    return ideal_min + sum(
        1.0 - probabilities[m]
        for m in range(ideal_min, k)
    )


def modulo_stream_sizes(k, g):
    """
    Return the exact stream sizes produced by q mod g for q=0..k-1.
    """
    if g < 1:
        raise ValueError("g must be at least 1")
    if k < 0:
        raise ValueError("k must be non-negative")

    base, remainder = divmod(k, g)
    return [
        base + (1 if j < remainder else 0)
        for j in range(g)
    ]


def calculate_imbalance(n, k, g=1):
    """
    Calculate exact expected peak loads and imbalance factors for:
      1. node-level routing of all k requests; and
      2. oblivious modulo assignment across g GPU streams.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if k < 0:
        raise ValueError("k must be non-negative")
    if g < 1:
        raise ValueError("g must be at least 1")

    slot_layout = balanced_slot_groups(n)

    # Node-level metrics
    ideal_node = math.ceil(k / n)
    exp_M_node = expected_maximum(n, k)
    exp_I_node = exp_M_node / ideal_node if ideal_node > 0 else 1.0

    # Multi-GPU metrics
    stream_sizes = modulo_stream_sizes(k, g)
    ideal_gpu = max(
        (math.ceil(stream_k / n) for stream_k in stream_sizes),
        default=0,
    )

    # Cache per distinct stream size because modulo assignment has at most two.
    stream_cdfs = {}
    stream_expected = {}

    for stream_k in sorted(set(stream_sizes)):
        if stream_k == 0:
            stream_cdfs[stream_k] = (0, {})
            stream_expected[stream_k] = 0.0
        else:
            ideal_min, probabilities, _ = compute_cum_probabilities(n, stream_k)
            stream_cdfs[stream_k] = (ideal_min, probabilities)
            stream_expected[stream_k] = expected_maximum(n, stream_k)

    exp_M_streams = [
        stream_expected[stream_k]
        for stream_k in stream_sizes
    ]

    if k == 0:
        exp_M_global = 0.0
    elif g == 1:
        exp_M_global = exp_M_node
    else:
        max_stream_size = max(stream_sizes)

        exp_M_global = ideal_gpu
        for m in range(ideal_gpu, max_stream_size):
            product_cdf = 1.0

            for stream_k in stream_sizes:
                ideal_min, probabilities = stream_cdfs[stream_k]
                product_cdf *= cdf_at(
                    m,
                    stream_k,
                    ideal_min,
                    probabilities,
                )

            exp_M_global += 1.0 - product_cdf

    exp_I_global = (
        exp_M_global / ideal_gpu
        if ideal_gpu > 0
        else 1.0
    )

    return {
        "slot_layout": slot_layout,
        "ideal_node": ideal_node,
        "exp_M_node": exp_M_node,
        "exp_I_node": exp_I_node,
        "stream_sizes": stream_sizes,
        "exp_M_streams": exp_M_streams,
        "ideal_gpu": ideal_gpu,
        "exp_M_global": exp_M_global,
        "exp_I_global": exp_I_global,
    }


def print_single_report(result, n, k, g):
    """Prints single-run execution metrics summary."""
    layout = result["slot_layout"]

    print("=" * 72)
    print(
        f" CONFIGURATION: n={n} nodes | k={k} inputs | "
        f"g={g} GPUs/node"
    )
    print("=" * 72)

    print("\n--- Redis hash-slot ownership ---")
    if layout["high_nodes"] == 0:
        print(
            f" {n} nodes x {layout['low_slots']} slots "
            f"(p = {layout['p_low']:.12f} = 1/n)"
        )
    else:
        print(
            f" {layout['high_nodes']} nodes x "
            f"{layout['high_slots']} slots "
            f"(p = {layout['p_high']:.12f})"
        )
        print(
            f" {layout['low_nodes']} nodes x "
            f"{layout['low_slots']} slots "
            f"(p = {layout['p_low']:.12f})"
        )

    overhead_node = (result['exp_I_node'] - 1) * 100
    lb_node = 1.0 / result['exp_I_node'] if result['exp_I_node'] > 0 else 1.0
    frac_imb_node = 1.0 - lb_node

    print(
        "\n--- 1. Node-level metrics "
        "(all k inputs distributed across n nodes) ---"
    )
    print(
        f" Ideal Max Load (L_ideal)     : "
        f"{result['ideal_node']} calls/node"
    )
    print(
        f" Exact Expected Max (E[M])    : "
        f"{result['exp_M_node']:.6f} calls"
    )
    print(
        f" Expected Imbalance Factor    : "
        f"{result['exp_I_node']:.6f} (E[I], +{overhead_node:.2f}% overhead)"
    )
    print(
        f" Load Balance LB (1/E[I])     : "
        f"{lb_node:.6f} (fractional imbalance 1-LB = {frac_imb_node:.6f})"
    )

    if g > 1:
        overhead_gpu = (result['exp_I_global'] - 1) * 100
        lb_gpu = 1.0 / result['exp_I_global'] if result['exp_I_global'] > 0 else 1.0
        frac_imb_gpu = 1.0 - lb_gpu

        print(
            f"\n--- 2. Multi-GPU device metrics "
            f"(g={g} modulo streams) ---"
        )
        print(
            f" Stream sizes                 : "
            f"{format_stream_summary(result['stream_sizes'])}"
        )
        print(
            f" Ideal Load per GPU           : "
            f"{result['ideal_gpu']} calls/GPU"
        )

        distinct = {}
        for size, expected in zip(
            result["stream_sizes"],
            result["exp_M_streams"],
        ):
            distinct[size] = expected

        for size in sorted(distinct, reverse=True):
            print(
                f" E[M] for {size:>5} requests       : "
                f"{distinct[size]:.6f} calls"
            )

        print(
            f" Global Bottleneck E[M_glob]  : "
            f"{result['exp_M_global']:.6f} calls"
        )
        print(
            f" Global Imbalance Factor      : "
            f"{result['exp_I_global']:.6f} (E[I_glob], +{overhead_gpu:.2f}% overhead)"
        )
        print(
            f" Global Load Balance LB       : "
            f"{lb_gpu:.6f} (fractional imbalance 1-LB = {frac_imb_gpu:.6f})"
        )

    print("=" * 72)


def run_grid_search(nodes_list, inputs_list, gpus_list, output_file=None, max_only=False):
    """
    Evaluate the imbalance across a parameter grid.

    CSV columns:
      n, k, g, E, slot_remainder

    E is the global GPU imbalance for g>1 and the node imbalance for g=1.
    If max_only is True, prints only the single configuration with highest imbalance.
    """
    rows = [("n", "k", "g", "E", "slot_remainder")]
    results = []
    max_combo = None
    max_imbalance = -1.0
    max_result_dict = None

    for n in nodes_list:
        for k in inputs_list:
            for g in gpus_list:
                result = calculate_imbalance(n, k, g)
                imbalance = (
                    result["exp_I_global"]
                    if g > 1
                    else result["exp_I_node"]
                )
                remainder = result["slot_layout"]["high_nodes"]

                results.append((n, k, g, imbalance, remainder))
                rows.append(
                    (
                        str(n),
                        str(k),
                        str(g),
                        f"{imbalance:.6f}",
                        str(remainder),
                    )
                )

                if imbalance > max_imbalance:
                    max_imbalance = imbalance
                    max_combo = (n, k, g)
                    max_result_dict = result

    if max_only and max_combo is not None:
        best_n, best_k, best_g = max_combo
        print("=" * 72)
        print(" MAXIMUM EXPECTED LOAD IMBALANCE FACTOR IN GRID SEARCH (--max)")
        print(f" Grid Evaluated : {len(nodes_list)} nodes x {len(inputs_list)} inputs x {len(gpus_list)} GPUs ({len(results)} combinations)")
        print(f" Highest Combo  : n={best_n} nodes | k={best_k} inputs | g={best_g} GPUs/node")
        print(f" Highest E[I]   : {max_imbalance:.6f} (+{(max_imbalance-1)*100:.2f}% overhead)")
        print("=" * 72)
        print()
        print_single_report(max_result_dict, best_n, best_k, best_g)

        if output_file:
            max_row = [
                ("n", "k", "g", "E", "slot_remainder"),
                (str(best_n), str(best_k), str(best_g), f"{max_imbalance:.6f}", str(max_result_dict["slot_layout"]["high_nodes"]))
            ]
            csv_content = "\n".join(",".join(row) for row in max_row)
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(csv_content + "\n")
            print(f"\nSaved maximum configuration to {output_file}")
        return results

    csv_content = "\n".join(",".join(row) for row in rows)

    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(csv_content + "\n")
        print(
            f"Saved grid results ({len(results)} configurations) "
            f"to {output_file}"
        )
    else:
        print(csv_content)

    return results


def format_stream_summary(stream_sizes):
    """Compactly summarize one or two distinct modulo stream sizes."""
    counts = {}
    for size in stream_sizes:
        counts[size] = counts.get(size, 0) + 1

    return ", ".join(
        f"{count} stream{'s' if count != 1 else ''} x {size} requests"
        for size, count in sorted(counts.items(), reverse=True)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Exact Redis sharding load-imbalance calculator with integer "
            "16384-slot ownership and modulo GPU streams."
        )
    )

    parser.add_argument(
        "nodes_pos",
        type=str,
        nargs="?",
        default=None,
        help=(
            "Number of ML nodes (n), list, or range "
            "(e.g. 8, 1,2,4,8, or 1..8). Default: 8"
        ),
    )
    parser.add_argument(
        "inputs_pos",
        type=str,
        nargs="?",
        default=None,
        help=(
            "Concurrent inference calls (k), list, or range. Default: 100"
        ),
    )
    parser.add_argument(
        "gpus_pos",
        type=str,
        nargs="?",
        default=None,
        help=(
            "GPUs/devices per node (g), list, or range. Default: 1"
        ),
    )

    parser.add_argument(
        "-n",
        "--nodes",
        type=str,
        nargs="+",
        default=None,
        help="ML-node parameter or list/range for grid mode",
    )
    parser.add_argument(
        "-k",
        "--inputs",
        type=str,
        nargs="+",
        default=None,
        help="Input-count parameter or list/range for grid mode",
    )
    parser.add_argument(
        "-g",
        "--gpus",
        type=str,
        nargs="+",
        default=None,
        help="GPU-count parameter or list/range for grid mode",
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="Force grid-mode evaluation across all parameter combinations",
    )
    parser.add_argument(
        "--max",
        action="store_true",
        help="Find and display only the combination from the grid search with the highest expected load imbalance",
    )
    parser.add_argument(
        "--key-format",
        "--format",
        "--key-pattern",
        type=str,
        default="input_{r}_{i}",
        help="Custom key format template (supported for CLI compatibility)",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="Key prefix scheme (supported for CLI compatibility)",
    )
    parser.add_argument(
        "-o",
        "--output",
        "--csv",
        type=str,
        default=None,
        help="CSV output path for grid mode",
    )

    args = parser.parse_args()

    raw_nodes = (
        args.nodes
        if args.nodes is not None
        else args.nodes_pos
        if args.nodes_pos is not None
        else 8
    )
    raw_inputs = (
        args.inputs
        if args.inputs is not None
        else args.inputs_pos
        if args.inputs_pos is not None
        else 100
    )
    raw_gpus = (
        args.gpus
        if args.gpus is not None
        else args.gpus_pos
        if args.gpus_pos is not None
        else 1
    )

    nodes_list = parse_int_list(raw_nodes)
    inputs_list = parse_int_list(raw_inputs)
    gpus_list = parse_int_list(raw_gpus)

    for name, values, minimum in (
        ("nodes", nodes_list, 1),
        ("inputs", inputs_list, 0),
        ("gpus", gpus_list, 1),
    ):
        if not values or any(value < minimum for value in values):
            parser.error(f"{name} must contain integers >= {minimum}")

    is_grid = (
        args.grid
        or args.max
        or args.output is not None
        or len(nodes_list) > 1
        or len(inputs_list) > 1
        or len(gpus_list) > 1
    )

    if is_grid:
        run_grid_search(
            nodes_list,
            inputs_list,
            gpus_list,
            output_file=args.output,
            max_only=args.max,
        )
    else:
        n = nodes_list[0]
        k = inputs_list[0]
        g = gpus_list[0]

        result = calculate_imbalance(n, k, g)
        print_single_report(result, n, k, g)
