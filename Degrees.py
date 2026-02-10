import numpy as np
from numba import njit, prange
from sklearn.metrics import classification_report, confusion_matrix
from data_loader import load_graph_and_labels
import pandas as pd


# ===================== Hyperparameters =====================
MU = 0.5
ALPHA = 2 / (2 + MU)
N_ITER = 20

SIGMAS = [0.0, 0.5, 1.0]
MODES = ["undirected", "directed"]

SEED_FRACS = [0.005]
RANDOM_SEED = 42
# ===========================================================


# ===================== Load data ============================
print("[Data] Loading graph...")
df, merged, illicit_set, licit_set, known_ids = load_graph_and_labels()

edges = df[["addr_id1", "addr_id2"]].to_numpy(np.int64)
nodes_unique = np.unique(edges)

node_to_idx = {n: i for i, n in enumerate(nodes_unique)}
idx_to_node = np.array(nodes_unique, dtype=np.int64)
N = len(nodes_unique)

src = np.array([node_to_idx[a] for a in edges[:, 0]], dtype=np.int64)
dst = np.array([node_to_idx[b] for b in edges[:, 1]], dtype=np.int64)

print(f"[Graph] Nodes={N}, Edges={len(src)}")
# ===========================================================


# ===================== Labels ===============================
y_true = -np.ones(N, dtype=np.int32)

illicit_idx = np.array([node_to_idx[n] for n in illicit_set if n in node_to_idx], dtype=np.int64)
licit_idx   = np.array([node_to_idx[n] for n in licit_set   if n in node_to_idx], dtype=np.int64)

y_true[illicit_idx] = 1
y_true[licit_idx]   = 0
known_mask = (y_true != -1)

print("\n[Labels]")
print("  Licit   :", len(licit_idx))
print("  Illicit :", len(illicit_idx))
# ===========================================================


# ===================== Degrees ==============================
deg = np.zeros(N, dtype=np.float64)
deg_out = np.zeros(N, dtype=np.float64)
deg_in = np.zeros(N, dtype=np.float64)

for i, j in zip(src, dst):
    deg[i] += 1
    deg[j] += 1
    deg_out[i] += 1
    deg_in[j] += 1
# ===========================================================


# ===================== CSR builders =========================
def build_csr(N, row, col):
    order = np.argsort(row)
    row = row[order]
    col = col[order]

    indptr = np.zeros(N + 1, dtype=np.int64)
    np.add.at(indptr, row + 1, 1)
    indptr = np.cumsum(indptr)
    return indptr, col.astype(np.int64)


# Undirected
src_u = np.concatenate([src, dst])
dst_u = np.concatenate([dst, src])
indptr_u, indices_u = build_csr(N, src_u, dst_u)

# Directed: incoming adjacency
indptr_in, indices_in = build_csr(N, dst, src)
# ===========================================================


# ===================== Diffusion kernels ====================
@njit(parallel=True, fastmath=True)
def propagate_undirected_csr(indptr, indices, deg, F, Y, alpha, sigma):
    N = F.shape[0]
    F_new = np.empty_like(F)

    for i in prange(N):
        di = deg[i]
        if di < 1.0:
            di = 1.0

        s0 = 0.0
        s1 = 0.0

        for p in range(indptr[i], indptr[i + 1]):
            j = indices[p]
            dj = deg[j]
            if dj < 1.0:
                dj = 1.0
            w = 1.0 / (dj ** (1.0 - sigma))
            s0 += F[j, 0] * w
            s1 += F[j, 1] * w

        norm = 1.0 / (di ** sigma)
        F_new[i, 0] = (1.0 - alpha) * Y[i, 0] + alpha * (s0 * norm)
        F_new[i, 1] = (1.0 - alpha) * Y[i, 1] + alpha * (s1 * norm)

    return F_new


@njit(parallel=True, fastmath=True)
def propagate_directed_in_csr(indptr_in, indices_in, deg_out, deg_in, F, Y, alpha, sigma):
    N = F.shape[0]
    F_new = np.empty_like(F)

    for j in prange(N):
        dij = deg_in[j]
        if dij < 1.0:
            dij = 1.0

        s0 = 0.0
        s1 = 0.0

        for p in range(indptr_in[j], indptr_in[j + 1]):
            i = indices_in[p]
            doi = deg_out[i]
            if doi < 1.0:
                doi = 1.0
            w = 1.0 / (doi ** (1.0 - sigma))
            s0 += F[i, 0] * w
            s1 += F[i, 1] * w

        norm = 1.0 / (dij ** sigma)
        F_new[j, 0] = (1.0 - alpha) * Y[j, 0] + alpha * (s0 * norm)
        F_new[j, 1] = (1.0 - alpha) * Y[j, 1] + alpha * (s1 * norm)

    return F_new
# ===========================================================


# ===================== Experiments ==========================
for mode in MODES:
    for sigma in SIGMAS:
        for seed_frac in SEED_FRACS:

            print("\n" + "=" * 70)
            print(f"[RUN] mode={mode} | sigma={sigma} | seed_frac={seed_frac}")
            print("=" * 70)

            # ----- Degree-based seeding -----
            degree_used = deg if mode == "undirected" else deg_out

            k_ill = max(1, int(len(illicit_idx) * seed_frac))
            k_lic = max(1, int(len(licit_idx) * seed_frac))

            ill_sorted = illicit_idx[np.argsort(degree_used[illicit_idx])[::-1]]
            lic_sorted = licit_idx[np.argsort(degree_used[licit_idx])[::-1]]

            seed_ill = ill_sorted[:k_ill]
            seed_lic = lic_sorted[:k_lic]

            print("Seeds licit:", len(seed_lic))
            print("Seeds illicit:", len(seed_ill))

            # ----- Masks -----
            L_mask = np.zeros(N, dtype=np.bool_)
            L_mask[seed_ill] = True
            L_mask[seed_lic] = True
            U_mask = ~L_mask

            # ===================================================
            #   NORMALIZED Y  (Avrachenkov-style)
            # ===================================================
            Y = np.zeros((N, 2), dtype=np.float64)

            Y[seed_lic, 0] = 1.0 / len(seed_lic)
            Y[seed_ill, 1] = 1.0 / len(seed_ill)

            print("Initial mass licit  :", Y[:, 0].sum())
            print("Initial mass illicit:", Y[:, 1].sum())

            F = Y.copy()

            # ----- Diffusion -----
            for _ in range(N_ITER):
                if mode == "undirected":
                    F = propagate_undirected_csr(
                        indptr_u, indices_u, deg, F, Y, ALPHA, sigma
                    )
                else:
                    F = propagate_directed_in_csr(
                        indptr_in, indices_in, deg_out, deg_in, F, Y, ALPHA, sigma
                    )

            # ----- Evaluation -----
            y_pred = (F[:, 1] > F[:, 0]).astype(np.int32)
            eval_mask = U_mask & known_mask

            yt = y_true[eval_mask]
            yp = y_pred[eval_mask]

            print(classification_report(
                yt, yp,
                target_names=["licit", "illicit"],
                zero_division=0
            ))

            cm = confusion_matrix(yt, yp, labels=[0, 1])
            print(cm)

print("\n[Done]")
