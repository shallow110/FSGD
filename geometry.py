import numpy as np
from sklearn.neighbors import NearestNeighbors


def standardize(y):
    values = np.log1p(y)
    median = np.median(values, axis=0)
    mad = 1.4826 * np.median(np.abs(values - median), axis=0)
    scale = np.where(mad > 1e-8, mad, np.maximum(values.std(axis=0), 1e-6))
    return ((values - median) / scale).astype(np.float32)


def local_geometry(x, z):
    n, dim = x.shape
    neighbors = NearestNeighbors(n_neighbors=min(32, n - 1)).fit(z)
    indices = neighbors.kneighbors(return_distance=False)
    preserving = np.zeros((n, dim, 8), dtype=np.float32)
    changing = np.zeros((n, dim, 3), dtype=np.float32)
    x = x.astype(np.float64, copy=False)
    z = z.astype(np.float64, copy=False)
    for i, rows in enumerate(indices):
        dx, dz = x[rows], z[rows]
        mapping = np.linalg.lstsq(dx - dx.mean(0), dz - dz.mean(0), rcond=1e-8)[0]
        u, singular, _ = np.linalg.svd(mapping, full_matrices=True)
        rank = np.count_nonzero(singular > 1e-6)
        p, c = min(8, dim - rank), min(3, rank)
        preserving[i, :, :p] = u[:, rank:rank + p]
        changing[i, :, :c] = u[:, :c]
    return preserving, changing, indices[:, 0].copy()


def select_targets(z, cost, feasible):
    pool = np.flatnonzero(feasible)
    if not pool.size:
        raise ValueError("At least one feasible record is required")
    pool = pool[np.argsort(cost[pool], kind="stable")[:1536]]
    points = z[pool]
    nearest = np.full(len(pool), np.inf)
    selected = []
    for _ in range(min(12, len(pool))):
        i = nearest.argmax()
        selected.append(pool[i])
        nearest = np.minimum(nearest, np.linalg.norm(points - points[i], axis=1))
        nearest[i] = -np.inf
    return np.array(selected)
