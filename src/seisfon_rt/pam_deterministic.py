"""Deterministic PAM k-medoids (greedy BUILD + best-improvement SWAP). Used by steps 3a and 3b (event balancing)."""
import numpy as np


def kmedoids_pam(X, k, max_iter=200):
    """Deterministic PAM: greedy BUILD (first medoid = most central point) then best-improvement SWAP until no swap
    lowers the total distance. Returns sorted medoid indices. Vectorised: O(k n^2) per sweep."""
    X = np.asarray(X, float)
    n = len(X)
    if n <= k:
        return np.arange(n)
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)            # symmetric
    # Row c of np.minimum(d[None, :], D) holds min(d_j, D_jc) over j; summing rows (contiguous) gives exactly the
    # same floating-point totals as summing each candidate's column vector, so ties resolve as in a plain loop.
    med = [int(np.argsort(D.sum(1))[0])]
    near = D[:, med[0]].copy()
    while len(med) < k:
        cost = np.minimum(near[None, :], D).sum(1)
        cost[med] = np.inf
        c = int(np.argmin(cost)); med.append(c); near = np.minimum(near, D[:, c])
    med = np.array(med)
    cost = D[:, med].min(1).sum()
    for _ in range(max_iter):
        is_med = np.zeros(n, bool); is_med[med] = True
        best = (cost, None, None)
        for i in range(k):
            d_wo = D[:, np.delete(med, i)].min(1)
            c_all = np.minimum(d_wo[None, :], D).sum(1)
            c_all[is_med] = np.inf
            for c in np.where(c_all < best[0] - 1e-12)[0]:               # first strictly better swap, in order
                if c_all[c] < best[0] - 1e-12:
                    best = (c_all[c], i, int(c))
        if best[1] is None:
            break
        med[best[1]] = best[2]; cost = best[0]
    return np.sort(med)
