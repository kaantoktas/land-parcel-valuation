"""Global Moran's I and Local Moran's I (LISA) with k-nearest-neighbour weights."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def knn_weights(x, y, k: int = 8) -> np.ndarray:
    """Row-standardised k-NN neighbour index matrix (n, k); each neighbour has weight 1/k."""
    tree = cKDTree(np.c_[x, y])
    _, idx = tree.query(np.c_[x, y], k=k + 1)
    return idx[:, 1:]


def global_morans_i(values, nbrs, permutations: int = 999, seed: int = 42) -> dict:
    z = np.asarray(values, float)
    z = z - z.mean()
    n, k = nbrs.shape

    def _i(zz):
        lag = zz[nbrs].mean(axis=1)            # row-standardised spatial lag
        return (zz @ lag) / (zz @ zz)          # I = (n/S0)·z'Wz/z'z with S0 = n (row-standardised W)

    obs = _i(z)
    rng = np.random.default_rng(seed)
    sims = np.array([_i(rng.permutation(z)) for _ in range(permutations)])
    expected = -1.0 / (n - 1)
    p = (np.sum(sims >= obs) + 1) / (permutations + 1) if obs >= expected else \
        (np.sum(sims <= obs) + 1) / (permutations + 1)
    return {"I": float(obs), "expected_I": expected, "z_score": float((obs - sims.mean()) / sims.std()),
            "p_value": float(p), "permutations": permutations, "k_neighbours": k, "n": n}


def local_morans_i(values, nbrs, permutations: int = 999, seed: int = 42, alpha: float = 0.05):
    """LISA with conditional randomisation. Returns Ii, pseudo p-values and cluster labels."""
    z = np.asarray(values, float)
    z = (z - z.mean()) / z.std()
    n, k = nbrs.shape
    lag = z[nbrs].mean(axis=1)
    Ii = z * lag
    rng = np.random.default_rng(seed)
    p = np.empty(n)
    for i in range(n):
        others = np.delete(z, i)
        draws = np.array([rng.choice(others, size=k, replace=False).mean() for _ in range(permutations)])
        sim = z[i] * draws
        larger = np.sum(sim >= Ii[i]) if Ii[i] >= 0 else np.sum(sim <= Ii[i])
        p[i] = (larger + 1) / (permutations + 1)
    quad = np.where(z > 0, np.where(lag > 0, "High-High", "High-Low"),
                    np.where(lag > 0, "Low-High", "Low-Low"))
    cluster = np.where(p < alpha, quad, "Not significant")
    return Ii, p, cluster
