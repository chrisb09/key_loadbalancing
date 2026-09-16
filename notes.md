# Theoretical Load-Imbalance Analysis

## 1. Probabilistic Routing Mechanism

SmartSim and SmartRedis provide an infrastructure for coupling numerical simulations with machine-learning inference through a Redis or Redis Cluster backend [6]. In a clustered backend, SmartRedis stores a copy of a model on each database shard. Although the public documentation states only that the model copy is selected according to data locality [2], the SmartRedis cluster implementation uses the **first input tensor key** as the routing key when dispatching an inference command [1].

Let $q\in\{0,\ldots,k-1\}$ index an inference request, and let $K_q$ denote the first input tensor key of request $q$. Redis Cluster assigns this key to the hash slot

$$
H_q = \operatorname{CRC16}(K_q)\bmod 16384,
$$

subject to Redis hash-tag semantics: if a key contains a valid `{...}` substring, only the enclosed substring is hashed [3].

Redis uses CRC-16/XMODEM and retains 14 of its 16 output bits. The Redis Cluster specification reports that, in Redis's tests, CRC16 “behaved remarkably well in distributing different kinds of keys evenly” across the 16,384 slots [3]. This is empirical evidence for approximately uniform placement of ordinary key sets; it is not a mathematical guarantee for every possible family of structured keys.

The modulo operation itself introduces no modulo bias if the 16-bit CRC output is uniform, because

$$
2^{16}=4\cdot 2^{14}.
$$

Thus, every one of the $2^{14}=16384$ slots has exactly four preimages in the 16-bit CRC output space. The relevant modeling assumption is therefore that CRC16 behaves approximately uniformly on the application-generated first-input keys.

Let $s_r$ denote the number of hash slots assigned to primary node $r$, where

$$
\sum_{r=0}^{n-1}s_r=16384.
$$

Under the approximately uniform slot-hash assumption, the probability that a request is routed to node $r$ is

$$
p_r=\frac{s_r}{16384}.
$$

Redis permits slots to be moved between nodes during resharding, so $s_r$ need not be identical for all nodes [3]. If the slots are distributed as evenly as possible, define

$$
b=\left\lfloor\frac{16384}{n}\right\rfloor,
\qquad
a=16384\bmod n.
$$

Then $a$ nodes receive $b+1$ slots, while the remaining $n-a$ nodes receive $b$ slots:

$$
p_r\in
\left\{
\frac{b}{16384},
\frac{b+1}{16384}
\right\}.
$$

If $n$ divides 16,384 exactly and the slots are evenly assigned, this simplifies to

$$
p_r=\frac{1}{n},
\qquad
r\in\{0,\ldots,n-1\}.
$$

For the examples below, $n=8$, so each node may hold exactly $16384/8=2048$ slots and $p_r=1/8$.

The probabilistic model additionally assumes that the first-input keys used by the concurrently issuing ranks induce independent slot assignments. It does **not** require new keys to be generated at every simulation timestep. If the same first-input keys are reused in subsequent timesteps, the node assignment is fixed and the same occupancy imbalance may recur at every step. Consequently, the expectation derived below is over the placement of the application's key family, rather than over temporal rerandomization.

---

## 2. Multinomial Distribution of Inference Tasks

Let $k\in\mathbb N$ be the number of concurrently issued inference requests, and let $X_r$ be the number routed to node $r$. Under independent routing with node probabilities

$$
\boldsymbol p=(p_0,\ldots,p_{n-1}),
$$

the allocation vector follows a multinomial distribution:

$$
\boldsymbol X=(X_0,\ldots,X_{n-1})
\sim
\operatorname{Multinomial}(k;p_0,\ldots,p_{n-1}).
$$

Its probability mass function is

$$
\Pr(X_0=k_0,\ldots,X_{n-1}=k_{n-1})
=
\frac{k!}{\prod_{r=0}^{n-1}k_r!}
\prod_{r=0}^{n-1}p_r^{k_r},
$$

subject to

$$
\sum_{r=0}^{n-1}k_r=k,
\qquad
k_r\ge 0.
$$

For equal slot assignments, $p_r=1/n$, and the expression reduces to

$$
\Pr(X_0=k_0,\ldots,X_{n-1}=k_{n-1})
=
\frac{k!}{\prod_{r=0}^{n-1}k_r!}
\left(\frac1n\right)^k.
$$

---

## 3. Quantification of Load Imbalance

In a perfectly balanced allocation, the smallest possible maximum load on any node is

$$
L_{\mathrm{ideal}}
=
\left\lceil\frac{k}{n}\right\rceil.
$$

Define the realized peak node load by

$$
M(k,n)
=
\max_{0\le r<n}X_r
$$

and the **load imbalance factor** by

$$
I(\boldsymbol X)
=
\frac{M(k,n)}{L_{\mathrm{ideal}}}.
$$

Thus:

- **Perfect balance:** $I=1$.
- **Worst-case hotspot:**
  $$
  I=\frac{k}{\lceil k/n\rceil},
  $$
  when all $k$ requests are routed to one node.

Because $L_{\mathrm{ideal}}$ is deterministic,

$$
\mathbb E[I]
=
\frac{\mathbb E[M(k,n)]}{L_{\mathrm{ideal}}}.
$$

### 3.1 Relation to Classical Parallel Load-Balancing Metrics

In classical high-performance computing literature, **load balance** is traditionally defined as the ratio of average to maximum computation time:

$$
LB = \frac{\operatorname{avg}(t_{\mathrm{comp}})}{\max(t_{\mathrm{comp}})} \in (0, 1].
$$

In that context, the term **load imbalance** (or fractional load imbalance) is often defined as

$$
\lambda = 1 - LB = 1 - \frac{\operatorname{avg}(t_{\mathrm{comp}})}{\max(t_{\mathrm{comp}})} = \frac{\max(t_{\mathrm{comp}}) - \operatorname{avg}(t_{\mathrm{comp}})}{\max(t_{\mathrm{comp}})} \in [0, 1).
$$

Here, $\lambda = 0$ corresponds to perfect balance, and $\lambda$ is strictly bounded in $[0, 1)$, quantifying the fraction of total parallel compute capacity lost to waiting at synchronization barriers.

In contrast, its reciprocal

$$
\frac{1}{LB} = \frac{\max(t_{\mathrm{comp}})}{\operatorname{avg}(t_{\mathrm{comp}})} \ge 1
$$

is naturally an **imbalance factor** (or **imbalance ratio**): a value of $1.0$ indicates perfect balance, while $1.25$ indicates that the slowest process computes $25\%$ longer than average.

For a discrete allocation of $k$ requests across $n$ resources, the average occupancy is $\bar{X} = k/n$, while the best achievable integer peak load is $L_{\mathrm{ideal}} = \lceil k/n \rceil$. Our discrete metric

$$
I(\boldsymbol X) = \frac{M(k,n)}{L_{\mathrm{ideal}}} \approx \frac{\max(X)}{\operatorname{avg}(X)} = \frac{1}{LB}
$$

is therefore a discrete **load imbalance factor**. We also define the corresponding **relative imbalance overhead** (penalty above the ideal allocation) as

$$
\Delta = I(\boldsymbol X) - 1 = \frac{M(k,n) - L_{\mathrm{ideal}}}{L_{\mathrm{ideal}}} \ge 0,
$$

typically reported as a percentage $(I - 1) \times 100\%$. When $n \mid k$, $L_{\mathrm{ideal}} = \bar{X}$, yielding the exact identities $I = 1/LB$ and $\lambda = (I - 1)/I$.

To maintain clarity and avoid confusion with bounded fractional metrics $\lambda \in [0, 1)$, throughout this analysis we distinguish between:
1. the **load imbalance factor** $I \ge 1.0$ (latency multiplier);
2. the **relative imbalance overhead** $(I - 1) \times 100\%$ (percentage penalty above ideal); and
3. the general phenomenon of **load imbalance** (skew in resource distribution).

### 3.2 Exact Distribution via Generating Functions

For general node probabilities $p_r$, the cumulative distribution of the maximum load can be written as

$$
\Pr(M(k,n)\le m)
=
k![x^k]
\prod_{r=0}^{n-1}
\left(
\sum_{j=0}^{m}
\frac{(p_rx)^j}{j!}
\right).
$$

For equal node probabilities $p_r=1/n$, this becomes

$$
\Pr(M(k,n)\le m)
=
\frac{k!}{n^k}
[x^k]
\left(
\sum_{j=0}^{m}
\frac{x^j}{j!}
\right)^n.
$$

This is the standard exponential-generating-function formulation for the exact cumulative distribution of the maximum of multinomial occupancy counts [4]. The discrete tail-sum identity then yields

$$
\mathbb E[M(k,n)]
=
\sum_{m=0}^{k-1}
\left[
1-\Pr(M(k,n)\le m)
\right].
$$

The coefficient can be evaluated exactly through truncated polynomial convolution or through the recurrence described by Ewens and Wilf [4].

### 3.3 Interpretation as Execution-Time Imbalance

The load imbalance factor is directly interpretable as a latency or makespan factor under the following service-model assumptions:

1. the inference requests form a synchronized batch;
2. their computational costs are approximately equal;
3. the nodes or GPU devices have comparable throughput;
4. requests assigned to the same resource are effectively serialized, or their completion time scales proportionally with the assigned request count; and
5. there is no work stealing or dynamic rerouting between resources.

If each inference request requires approximately $\tau$ units of service time under these assumptions, then

$$
T_{\mathrm{batch}}
\approx
\tau M(k,n)
=
\tau L_{\mathrm{ideal}} I(\boldsymbol X)
=
T_{\mathrm{ideal}} \cdot I(\boldsymbol X).
$$

Without these assumptions, $I$ should be interpreted as a **request-count imbalance factor** rather than as a guaranteed runtime penalty.

### 3.4 Example: $k=100$, $n=8$

Consider a workflow in which 100 ranks issue $k=100$ concurrent inference requests across $n=8$ ML nodes. The ideal maximum load is

$$
L_{\mathrm{ideal}}
=
\left\lceil\frac{100}{8}\right\rceil
=
13,
$$

corresponding to four nodes receiving 13 requests and four nodes receiving 12 requests.

Exact evaluation gives

```text
Nodes (n)                   : 8
Inputs (k)                  : 100
Exact E[M]                  : 17.746239
Exact Imbalance Factor E[I] : 1.365095
Relative Overhead (E[I]-1)  : 36.51%
Load Balance LB (1/E[I])    : 0.732550
Fractional Imbalance (1-LB) : 0.267450
```

Therefore,

$$
\mathbb E[M(100,8)]
\approx
17.746239
$$

and

$$
\mathbb E[I]
=
\frac{17.746239}{13}
\approx
1.365095.
$$

The expected peak request count is approximately $36.51\%$ above the ideal peak count (a relative imbalance overhead of $0.3651$). Under the service assumptions stated above, this corresponds to an expected critical-path factor of approximately $1.365$.

### 3.5 CLAIX-2023 Example: $k=96$, $n=8$

A CLAIX-2023 node contains 96 CPU cores, and each node in the ML segment additionally contains four NVIDIA H100 GPUs [7]. If 96 ranks each issue one inference request to $n=8$ ML nodes, then

$$
k=96
$$

and

$$
L_{\mathrm{ideal}}
=
\left\lceil\frac{96}{8}\right\rceil
=
12.
$$

Exact evaluation gives

```text
Nodes (n)                   : 8
Inputs (k)                  : 96
Exact E[M]                  : 17.144187
Exact Imbalance Factor E[I] : 1.428682
Relative Overhead (E[I]-1)  : 42.87%
Load Balance LB (1/E[I])    : 0.700000
Fractional Imbalance (1-LB) : 0.300000
```

Thus,

$$
\mathbb E[M(96,8)]
\approx
17.144187
$$

and

$$
\mathbb E[I]
=
\frac{17.144187}{12}
\approx
1.428682.
$$

The expected peak request count is therefore approximately $42.87\%$ above the ideal peak count.

---

## 4. Amplification of Relative Imbalance Through Multi-GPU Addressing

SmartRedis stores a separate copy of a model for every selected GPU. For `run_model_multigpu`, the device is selected deterministically as

$$
j
=
\texttt{first\_gpu}
+
(\texttt{offset}\bmod g),
$$

where $g=\texttt{num\_gpus}$. The documentation explicitly permits an MPI rank or thread identifier to be used as the offset [2].

We consider an **oblivious modulo assignment** in which the request or MPI-rank index $q$ is used as the offset without accounting for the Redis node on which its first input key resides:

$$
j(q)=q\bmod g.
$$

This is a natural baseline for a user who balances issuing ranks across the available GPU indices but does not perform placement-aware key or device selection.

Let

$$
k_j
=
\left|
\left\{
q\in\{0,\ldots,k-1\}:q\bmod g=j
\right\}
\right|
$$

be the number of requests assigned to GPU index $j$. Then

$$
\sum_{j=0}^{g-1}k_j=k
$$

and

$$
k_j
\in
\left\{
\left\lfloor\frac{k}{g}\right\rfloor,
\left\lceil\frac{k}{g}\right\rceil
\right\}.
$$

For GPU stream $j$, define the maximum load across the $n$ nodes as

$$
M_j(k_j,n)
=
\max_{0\le r<n}X_{r,j}.
$$

The global request-count bottleneck is

$$
M_{\mathrm{global}}(k,n,g)
=
\max_{0\le j<g}M_j(k_j,n).
$$

Assuming that the Redis slot of a request's first input key is approximately independent of its index modulo $g$, the stream maxima are independent and

$$
\Pr(M_{\mathrm{global}}\le m)
=
\prod_{j=0}^{g-1}
\Pr(M(k_j,n)\le m).
$$

The exact expected global peak is therefore

$$
\mathbb E[M_{\mathrm{global}}]
=
\sum_{m=0}^{\max_j k_j-1}
\left[
1-
\prod_{j=0}^{g-1}
\Pr(M(k_j,n)\le m)
\right].
$$

If $g\mid k$, then $k_j=k/g$ for every GPU index and the expression simplifies to

$$
\Pr(M_{\mathrm{global}}\le m)
=
\left[
\Pr\left(
M\left(\frac{k}{g},n\right)\le m
\right)
\right]^g.
$$

The ideal maximum per GPU is

$$
L_{\mathrm{ideal,GPU}}
=
\max_{0\le j<g}
\left\lceil\frac{k_j}{n}\right\rceil.
$$

When $g\mid k$, this becomes

$$
L_{\mathrm{ideal,GPU}}
=
\left\lceil\frac{k}{ng}\right\rceil.
$$

This baseline deliberately excludes slot-aware GPU assignment, Redis hash tags, and deliberate or brute-force key selection. Such techniques can reduce or eliminate the imbalance, but require application-specific placement logic. In particular, a user willing to coordinate the GPU assignment with the Redis slot mapping could choose devices more evenly; similarly, `{...}` hash tags or fitted key names could directly control the placement of the first input keys.

### 4.1 Example: $k=100$, $n=8$, $g=4$

With the modulo assignment, each GPU index receives

$$
k_j=\frac{100}{4}=25
$$

requests. For one GPU stream,

$$
\mathbb E[M(25,8)]
\approx
5.839078.
$$

Taking the maximum over four independent GPU streams gives

$$
\mathbb E[M_{\mathrm{global}}(100,8,4)]
\approx
6.965445.
$$

The ideal per-GPU maximum is

$$
L_{\mathrm{ideal,GPU}}
=
\left\lceil\frac{25}{8}\right\rceil
=
4.
$$

Consequently,

$$
\mathbb E[I_{\mathrm{global}}]
=
\frac{6.965445}{4}
\approx
1.741361.
$$

The expected global peak request count is approximately $74.14\%$ above the perfectly balanced per-GPU peak.

```text
Configuration                     : n=8, k=100, g=4
Requests per GPU stream           : 25
Ideal maximum per GPU             : 4
Single-stream expected maximum    : 5.839078
Global expected maximum           : 6.965445
Global load imbalance factor E[I] : 1.741361
Relative overhead (E[I]-1)        : 74.14%
```

This does **not** imply that four-GPU execution is slower than execution on one processing resource per node. The absolute peak decreases from approximately $17.75$ node-level requests to approximately $6.97$ requests on the busiest GPU. Rather, the four-GPU allocation is farther from its own lower ideal baseline (an expected relative imbalance overhead of $74.14\%$).

### 4.2 CLAIX-2023 Example: $k=96$, $n=8$, $g=4$

For 96 requests and four GPUs per node, each GPU index receives

$$
k_j=\frac{96}{4}=24
$$

requests, and the ideal load per GPU is

$$
L_{\mathrm{ideal,GPU}}
=
\frac{24}{8}
=
3.
$$

For one GPU stream,

$$
\mathbb E[M(24,8)]
\approx
5.662038.
$$

The expected maximum over all four GPU streams is

$$
\mathbb E[M_{\mathrm{global}}(96,8,4)]
\approx
6.768976.
$$

Therefore,

$$
\mathbb E[I_{\mathrm{global}}]
=
\frac{6.768976}{3}
\approx
2.256325.
$$

The expected global peak request count is approximately $125.63\%$ above the ideal per-GPU peak (a global load imbalance factor of $2.256$ or a relative overhead of $125.63\%$).

```text
Configuration                     : n=8, k=96, g=4
Requests per GPU stream           : 24
Ideal maximum per GPU             : 3
Single-stream expected maximum    : 5.662038
Global expected maximum           : 6.768976
Global load imbalance factor E[I] : 2.256325
Relative overhead (E[I]-1)        : 125.63%
```

As in the previous example, this is a relative imbalance with respect to the ideal four-GPU allocation, not a $125.63\%$ runtime increase relative to node-level or single-GPU execution.

---

## 5. Relation to Classical Occupancy Theory

The routing model is an instance of the classical one-choice **balls-into-bins problem**: $k$ independently hashed requests are placed into $n$ resources. Sharp asymptotic and high-probability bounds for the maximum occupancy are known across several load regimes [5].

For example, when $k=n$,

$$
M(n,n)
=
(1+o(1))
\frac{\ln n}{\ln\ln n}
$$

with high probability. More generally, Raab and Steger derive sharp upper and lower bounds for a broad range of relationships between the number of balls and bins [5]. These results establish that maximum-load imbalance is an expected structural property of independent one-choice placement, even when every destination is selected with equal probability.

The configurations considered here have small, fixed $n$ and moderate $k$. Consequently, the asymptotic theory is mainly useful for placing the analysis in the established balls-into-bins literature. For the practical configurations evaluated above, the exact generating-function calculation is substantially more informative.

Under the synchronized and homogeneous service model of Section 3.1, a node or GPU with a large occupancy determines the batch completion time while resources with smaller occupancies may become idle. If the same first-input keys are reused at every solver step, this underutilization may persist across timesteps rather than averaging out over time.

---

## 6. Actual Imbalance for Standard Key Naming (`input_r_i`) vs. Theoretical Expectation

In real application coupling, simulation ranks generate input keys according to a structured deterministic naming scheme, such as:

$$
K_{r,i} = \texttt{"input\_"} + r + \texttt{\_"} + i
$$

where $r \in \{0, \dots, \text{ranks}-1\}$ is the solver rank index and $i \in \{0, \dots, \text{inputs\_per\_rank}-1\}$ indexes inputs per rank (supporting multi-input models).

### 6.1 Theoretical Ensemble Average vs. Concrete Deterministic Keys

It is crucial to distinguish between two analytical perspectives:

1. **Theoretical Probabilistic Model ($\mathbb E[M]$):**  
   The mathematical model in Sections 2–4 assumes that input keys behave like **independent, identically distributed (i.i.d.) random variables** over the 16,384 Redis hash slots (the classical balls-into-bins paradigm). The expected maximum load $\mathbb E[M]$ represents the **ensemble mean** averaged over all possible random key sets. By Jensen's inequality and extreme value theory of maximum order statistics, the average maximum of random allocations is inflated by stochastic clustering (hotspots).

2. **Concrete Deterministic Allocation (`input_r_i`):**  
   In practice, application ranks generate structured sequential strings $K_{r,i}$. Passing structured sequences through CRC16/XMODEM produces a **deterministic slot assignment**. Crucially, sequential rank strings do not behave like independent random draws; instead, their hash values exhibit a **quasi-uniform dispersion** across the slot space.

Consequently, for structured key conventions, the **realized actual imbalance is often substantially lower than the theoretical random-key expectation**, demonstrating an advantageous load distribution property inherent to rank-indexed key formatting.

---

### 6.2 Evaluation of Standard Scenarios

Using `calculate_actual_imbalance.py`, we evaluate the actual deterministic slot placement and GPU assignments for standard configurations and compare them against the probabilistic theoretical expectation:

#### 1. 4-Node Cluster Scenario ($k=96$ Ranks, $n=4$ Nodes, $g=1$ GPU/Node)
- **Key sequence:** `input_0_0` through `input_95_0`.
- **Slot Allocation ($16384 / 4 = 4096$ slots/node):**
  - Node 0 (Slots 0–4095): 24 keys
  - Node 1 (Slots 4096–8191): 24 keys
  - Node 2 (Slots 8192–12287): 24 keys
  - Node 3 (Slots 12288–16383): 24 keys
- **Node Occupancy Vector ($X_0, \ldots, X_3$):** $[24, 24, 24, 24]$
- **Ideal Peak Node Load:** $L_{\mathrm{ideal}} = \lceil 96/4 \rceil = 24$
- **Actual Peak Node Load:** $M_{\mathrm{act}} = 24$
- **Actual Node Imbalance Factor:** $I_{\mathrm{act}} = 24 / 24 = 1.000000$ (**0.00% overhead — Perfect Balance**)
- **Theoretical Expected Imbalance Factor:** $\mathbb E[I] \approx 1.213689$ ($21.37\%$ random-key expected overhead)

#### 2. CLAIX-2023 Single-GPU Scenario ($k=96$ Ranks, $n=8$ Nodes, $g=1$ GPU/Node)
- **Key sequence:** `input_0_0` through `input_95_0`.
- **Node Occupancy Vector ($X_0, \ldots, X_7$):** $[14, 10, 10, 14, 10, 14, 14, 10]$
- **Ideal Peak Node Load:** $L_{\mathrm{ideal}} = \lceil 96/8 \rceil = 12$
- **Actual Peak Node Load:** $M_{\mathrm{act}} = 14$
- **Actual Node Imbalance Factor:** $I_{\mathrm{act}} = 14 / 12 \approx 1.166667$ ($16.67\%$ actual overhead)
- **Theoretical Expected Imbalance Factor:** $\mathbb E[I] \approx 1.428682$ ($42.87\%$ random-key expected overhead)

#### 3. CLAIX-2023 Multi-GPU Scenario ($k=96$ Ranks, $n=8$ Nodes, $g=4$ GPUs/Node)
- **GPU Load Matrix ($8 \times 4$):**
  ```text
  Node 0: [3, 4, 4, 3]    Node 4: [2, 3, 3, 2]
  Node 1: [2, 3, 3, 2]    Node 5: [3, 4, 4, 3]
  Node 2: [3, 2, 2, 3]    Node 6: [4, 3, 3, 4]
  Node 3: [4, 3, 3, 4]    Node 7: [3, 2, 2, 3]
  ```
- **Ideal Peak GPU Load:** $L_{\mathrm{ideal,GPU}} = \lceil 24/8 \rceil = 3$
- **Actual Peak GPU Load:** $M_{\text{act,GPU}} = 4$
- **Actual GPU Imbalance Factor:** $I_{\mathrm{act,GPU}} = 4 / 3 \approx 1.333333$ ($33.33\%$ actual overhead)
- **Theoretical Expected GPU Imbalance Factor:** $\mathbb E[I_{\mathrm{global}}] \approx 2.256325$ ($125.63\%$ random-key expected overhead)

#### 4. 100-Rank Multi-GPU Scenario ($k=100$ Ranks, $n=8$ Nodes, $g=4$ GPUs/Node)
- **GPU Load Matrix ($8 \times 4$):**
  ```text
  Node 0: [3, 4, 5, 3]    Node 4: [2, 3, 3, 2]
  Node 1: [2, 3, 3, 2]    Node 5: [3, 5, 4, 3]
  Node 2: [3, 2, 2, 3]    Node 6: [4, 3, 3, 5]
  Node 3: [5, 3, 3, 4]    Node 7: [3, 2, 2, 3]
  ```
- **Ideal Peak GPU Load:** $L_{\mathrm{ideal,GPU}} = \lceil 25/8 \rceil = 4$
- **Actual Peak GPU Load:** $M_{\text{act,GPU}} = 5$
- **Actual GPU Imbalance Factor:** $I_{\mathrm{act,GPU}} = 5 / 4 = 1.250000$ ($25.00\%$ actual overhead)
- **Theoretical Expected GPU Imbalance Factor:** $\mathbb E[I_{\mathrm{global}}] \approx 1.741361$ ($74.14\%$ random-key expected overhead)

---

### 6.3 Summary Comparison Table

| Scenario | $n$ | $k$ | $g$ | $L_{\mathrm{ideal}}$ | Actual Peak ($M_{\text{act}}$) | Actual Imbalance Factor ($I_{\text{act}}$) | Theo. Exp. Imbalance Factor ($\mathbb E[I]$) | Relative Overhead Actual vs. Theo. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4-Node Baseline** | 4 | 96 | 1 | 24 | 24 | **1.0000** | 1.2137 | **+0.00%** vs. +21.37% |
| **CLAIX-2023 Single GPU** | 8 | 96 | 1 | 12 | 14 | **1.1667** | 1.4287 | **+16.67%** vs. +42.87% |
| **CLAIX-2023 Multi-GPU** | 8 | 96 | 4 | 3 | 4 | **1.3333** | 2.2563 | **+33.33%** vs. +125.63% |
| **100-Rank Single GPU** | 8 | 100 | 1 | 13 | 15 | **1.1538** | 1.3651 | **+15.38%** vs. +36.51% |
| **100-Rank Multi-GPU** | 8 | 100 | 4 | 4 | 5 | **1.2500** | 1.7414 | **+25.00%** vs. +74.14% |

---

### 6.4 Key Insights & System Design Takeaways

1. **Structured Keys Avoid Stochastic Hotspots:**  
   The random multinomial model assumes keys are independent samples, which includes low-probability tail events where many keys fall into the same shard. Standard rank naming `input_r_i` creates sequential inputs (`input_0_0`, `input_1_0`, ...) whose CRC16 values distribute quasi-uniformly. For $n=4$ nodes, this yields a perfectly balanced distribution ($24$ keys per node). For $n=8$ nodes, it limits the node peak to 14 (vs 17.14 expected under random placement).

2. **Beneficial Rank-Interleaved Multi-GPU Mapping:**  
   SmartRedis assigns GPU target index as `offset % g` (with rank `r` passed as offset). In multi-GPU setups ($g=4$), consecutive solver ranks target GPUs `0, 1, 2, 3, 0, 1, ...` in round-robin order. Because CRC16 maps consecutive ranks across different nodes, the requests land evenly across GPU streams inside each node. For example, for $k=96, n=8, g=4$, the GPU load matrix shows per-GPU loads between 2 and 4 (peak 4), avoiding severe single-GPU bottlenecks.

3. **Deterministic Persistence Across Timesteps:**  
   Because solver ranks reuse the exact same key names (`input_r_0`) in every timestep, the realized distribution remains **identical and deterministic across solver timesteps**. For CLAIX-2023 ($n=8, k=96$), Nodes 0, 3, 5, and 6 handle 14 requests every step while Nodes 1, 2, 4, and 7 handle 10 requests. This creates a persistent **16.67% node overhead** and **33.33% GPU overhead** that never averages out over time, but remains significantly better than an unstructured random placement.

---

## References

<a id="ref-1"></a>
[1] CrayLabs, **SmartRedis cluster implementation**, `src/cpp/rediscluster.cpp`, routing of model execution using the first input key, line 685.  
<https://github.com/CrayLabs/SmartRedis/blob/develop/src/cpp/rediscluster.cpp#L685>  
Accessed 29 July 2026. The `develop` branch is mutable; for an archival publication, this reference should be replaced by a permalink to the exact commit used in the evaluated SmartRedis release.

<a id="ref-2"></a>
[2] CrayLabs, **“Data Structures,” SmartSim 0.8.0 documentation**, sections “Model: Executing” and “Support on Systems with Multiple GPUs.”  
<https://www.craylabs.org/docs/sr_data_structures.html>  
The documentation describes cluster execution as selecting a model copy based on data locality and specifies the device rule `first_gpu + offset mod num_gpus`.

<a id="ref-3"></a>
[3] Redis Ltd., **“Redis Cluster Specification,”** section “Key distribution model.”  
<https://redis.io/docs/latest/operate/oss_and_stack/reference/cluster-spec/>  
This specification defines the 16,384-slot key space, CRC-16/XMODEM parameters, the formula `CRC16(key) mod 16384`, hash-tag semantics, and Redis's empirical assessment of the resulting slot distribution.

<a id="ref-4"></a>
[4] W. J. Ewens and H. S. Wilf, **“Computing the Distribution of the Maximum in Balls-and-Boxes Problems, with Application to Clusters of Disease Cases,”** *Proceedings of the National Academy of Sciences*, vol. 104, no. 27, pp. 11189–11191, 2007.  
<https://doi.org/10.1073/pnas.0704691104>  
Open-access version: <https://pmc.ncbi.nlm.nih.gov/articles/PMC2040874/>

<a id="ref-5"></a>
[5] M. Raab and A. Steger, **“‘Balls into Bins’—A Simple and Tight Analysis,”** in *Randomization and Approximation Techniques in Computer Science (RANDOM 1998)*, Lecture Notes in Computer Science, vol. 1518, pp. 159–170, Springer, 1998.  
<https://doi.org/10.1007/3-540-49543-6_13>

<a id="ref-6"></a>
[6] S. Partee, M. Ellis, A. Rigazzi, A. E. Shao, S. Bachman, G. Marques, and B. Robbins, **“Using Machine Learning at Scale in Numerical Simulations with SmartSim: An Application to Ocean Climate Modeling,”** *Journal of Computational Science*, vol. 62, article 101707, 2022.  
<https://doi.org/10.1016/j.jocs.2022.101707>

<a id="ref-7"></a>
[7] RWTH Aachen University IT Center, **“CLAIX-2023 Compute Nodes.”**  
<https://help.itc.rwth-aachen.de/en/service/rhr4fjjutttf/article/fbd107191cf14c4b8307f44f545cf68a/>  
The system description specifies two 48-core Intel Xeon 8468 processors per node and four NVIDIA H100 GPUs per ML node.
