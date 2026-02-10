# Generalized Optimization Framework for Illicit Activity Detection in Bitcoin

This repository provides a scalable implementation of the **Generalized Optimization Framework** for graph-based semi-supervised learning proposed by:

> K. Avrachenkov, P. Gonçalves, A. Mishenin, M. Sokol  
> _Generalized Optimization Framework for Graph-based Semi-Supervised Learning_, SDM 2011

The implementation is designed for **large-scale graphs** and uses an **iterative fixed-point formulation**, avoiding matrix inversion or large linear system solvers.

---

## Problem Setting

Given a Bitcoin transaction graph:

- Nodes: **31,535,968**
- Edges: **34,769,058**
- Labeled nodes: **235,030**
  - Licit: 220,876
  - Illicit: 14,154

A small subset of labeled nodes is used as **seeds**.  
The goal is to infer labels for the remaining nodes by:

- enforcing smoothness over the graph
- preserving fidelity to known labels

Seed fraction:

- **0.5%**
- Licit seeds: **1,104**
- Illicit seeds: **70**

Evaluation is performed on the remaining labeled nodes (**233,856**).

---

## Method (Avrachenkov et al.)

Let:

- \( W \) — adjacency matrix
- \( D \) — degree matrix
- \( Y \) — label matrix
- \( F \) — class score matrix

The framework balances:

- smoothness over the graph
- closeness to initial labels

### Iterative formulation

\[
F^{t+1} = (1 - \alpha)Y + \alpha D^{-\sigma} W D^{\sigma - 1} F^t
\]

where

\[
\alpha = \frac{2}{2 + \mu}, \quad \mu = 0.5
\]

Number of iterations: **20**

---

## Repository structure

### `Degrees.py`

Degree-based seeding.

Seeds are selected as top nodes by:

- **degree** (undirected)
- **out-degree** (directed)

Experiments:

- Undirected diffusion
- Directed diffusion
- σ ∈ {0.0, 0.5, 1.0}

---

### `Page_rank.py`

PageRank-based seeding (directed graph).

Steps:

1. Compute directed PageRank
2. Select top PageRank nodes per class
3. Run normalized diffusion
4. Evaluate classification performance

Experiments:

- Directed diffusion only
- σ ∈ {0.0, 0.5, 1.0}

## Diffusion regimes

| σ   | Interpretation                   |
| --- | -------------------------------- |
| 0.0 | Random walk / PageRank diffusion |
| 0.5 | Symmetric normalization          |
| 1.0 | Strong degree normalization      |

---

## Class Mass Normalization

This repository uses **class-balanced initialization**:

\[
Y\_{i,c} = \frac{1}{|S_c|}
\]

so that

\[
\sum*i Y*{licit} = 1, \quad \sum*i Y*{illicit} = 1
\]

Initial mass (from logs):

Initial mass licit ≈ 1.0
Initial mass illicit ≈ 1.0

### Why this matters

Bitcoin labels are highly imbalanced:

- Licit ≈ 94%
- Illicit ≈ 6%

Mass normalization prevents the majority class from dominating the diffusion process.

---

## Relation to Previous Repository

Previous implementation:

**Generalized Optimization Framework**
https://github.com/ZeevWeizmann/Generalized_Optimization_Framework

| Repository | Initialization                 |
| ---------- | ------------------------------ |
| Previous   | Unnormalized (Y = 1 for seeds) |
| Current    | Mass-normalized per class      |

Results in the previous repository correspond to the **unnormalized setting**.

---

## Seeding Strategies

### 1. Degree-based

- Undirected: top **degree**
- Directed: top **out-degree**

### 2. PageRank-based (directed)

Seeds selected using **directed PageRank**

PageRank statistics:

- Mean: 3.17e-08
- Max: 2.23e-06

---

# Results

## Degree-based seeding

### Undirected

#### σ = 0.0

Precision (illicit): 0.65  
Recall (illicit): 0.21

| True \ Pred |   Licit | Illicit |
| ----------- | ------: | ------: |
| Licit       | 218,184 |   1,588 |
| Illicit     |  11,094 |   2,990 |

Accuracy: 0.95

---

#### σ = 0.5

| True \ Pred |   Licit | Illicit |
| ----------- | ------: | ------: |
| Licit       | 182,813 |  36,959 |
| Illicit     |   3,197 |  10,887 |

Precision: 0.23  
Recall: 0.77  
Accuracy: 0.83

---

#### σ = 1.0

| True \ Pred |   Licit | Illicit |
| ----------- | ------: | ------: |
| Licit       | 204,458 |  15,314 |
| Illicit     |  10,714 |   3,370 |

Precision: 0.18  
Recall: 0.24  
Accuracy: 0.89

---

### Directed

#### σ = 0.0

| True \ Pred |   Licit | Illicit |
| ----------- | ------: | ------: |
| Licit       | 173,760 |  46,012 |
| Illicit     |   1,793 |  12,291 |

Precision: 0.21  
Recall: 0.87  
Accuracy: 0.80

---

#### σ = 0.5

| True \ Pred |   Licit | Illicit |
| ----------- | ------: | ------: |
| Licit       | 170,503 |  49,269 |
| Illicit     |   1,714 |  12,370 |

Precision: 0.20  
Recall: 0.88  
Accuracy: 0.78

---

#### σ = 1.0

| True \ Pred |   Licit | Illicit |
| ----------- | ------: | ------: |
| Licit       | 122,267 |  97,505 |
| Illicit     |     621 |  13,463 |

Precision: 0.12  
Recall: 0.96  
Accuracy: 0.58

---

## PageRank-based seeding (Directed)

#### σ = 0.0

| True \ Pred |   Licit | Illicit |
| ----------- | ------: | ------: |
| Licit       | 177,002 |  42,770 |
| Illicit     |   4,912 |   9,172 |

Precision: 0.18  
Recall: 0.65  
Accuracy: 0.80

---

#### σ = 0.5

| True \ Pred |   Licit | Illicit |
| ----------- | ------: | ------: |
| Licit       | 172,686 |  47,086 |
| Illicit     |   4,441 |   9,643 |

Precision: 0.17  
Recall: 0.68  
Accuracy: 0.78

---

#### σ = 1.0

| True \ Pred |   Licit | Illicit |
| ----------- | ------: | ------: |
| Licit       | 152,585 |  67,187 |
| Illicit     |   1,378 |  12,706 |

Precision: 0.16  
Recall: 0.90  
Accuracy: 0.71
