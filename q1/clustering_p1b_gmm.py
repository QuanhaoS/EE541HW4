#!/usr/bin/env python3
"""
HW4 Problem 1 Part (b): Gaussian Mixture Model with EM.
- 3-component GMM on cluster dataset.
- Initialize γ from K-means (one-hot); compute initial μ, Σ, w from that γ.
- Run EM until convergence (log-likelihood); assign each point to argmax_k γ_k(x_n).
- Scatter (blue-red-green by true class), confusion matrix.
- Figures for class assignments at EM iterations 1, 2, 3, 4.
- Comparative discussion: K-means vs GMM/EM.
"""

import re
import numpy as np
from scipy.cluster.vq import kmeans2
import matplotlib.pyplot as plt

DATA_FILE = "cluster.txt"
N_CLUSTERS = 3
CLASS_ORDER = ["Head", "Ear_Left", "Ear_Right"]
COLORS_TRUE = {"Head": "blue", "Ear_Left": "red", "Ear_Right": "green"}
# Colors for assigned component in iteration figures (match class order when mapped)
COLORS_COMP = ["blue", "red", "green"]
TOL_LL = 1e-6
MAX_ITER = 200
REG_COV = 1e-6  # small diagonal for numerical stability


def load_cluster_txt(path: str):
    pattern = re.compile(
        r"^\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+"
        r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+"
        r"(\S+)\s*$"
    )
    x_list, y_list, class_list = [], [], []
    class_norm = {"Head": "Head", "Ear_left": "Ear_Left", "Ear_right": "Ear_Right"}
    with open(path) as f:
        for line in f:
            m = pattern.match(line)
            if not m:
                continue
            try:
                xi = float(m.group(1))
                yi = float(m.group(2))
            except ValueError:
                continue
            cl = m.group(3).strip()
            cl = class_norm.get(cl, cl)
            if cl not in CLASS_ORDER:
                continue
            x_list.append(xi)
            y_list.append(yi)
            class_list.append(cl)
    return np.array(x_list), np.array(y_list), class_list


def gaussian_pdf(X, mu, Sigma):
    """f(x; μ, Σ) for each row of X. X: (N, d), mu: (d,), Sigma: (d,d). Returns (N,)"""
    d = mu.shape[0]
    diff = X - mu
    L = np.linalg.cholesky(Sigma + REG_COV * np.eye(d))
    # solve L @ y = diff.T  ->  diff @ inv(Sigma) @ diff.T
    sol = np.linalg.solve(L, diff.T)
    maha = np.sum(sol ** 2, axis=0)
    log_det = 2 * np.sum(np.log(np.diag(L)))
    log_norm = -0.5 * (d * np.log(2 * np.pi) + log_det)
    return np.exp(log_norm - 0.5 * maha)


def e_step(X, w, mu, Sigma):
    """γ[k,n] = P(component k | x_n). Returns (K, N)."""
    K = len(w)
    N = X.shape[0]
    gamma = np.zeros((K, N))
    for k in range(K):
        gamma[k, :] = w[k] * gaussian_pdf(X, mu[k], Sigma[k])
    gamma /= gamma.sum(axis=0, keepdims=True)
    return gamma


def m_step(X, gamma):
    """Update w, mu, Sigma from γ. Returns w (K,), mu (K,d), Sigma (K,d,d)."""
    K, N = gamma.shape
    d = X.shape[1]
    Nk = gamma.sum(axis=1)
    w = Nk / N
    mu = np.zeros((K, d))
    Sigma = np.zeros((K, d, d))
    for k in range(K):
        if Nk[k] < 1e-20:
            continue
        mu[k] = (gamma[k, :] @ X) / Nk[k]
        diff = X - mu[k]
        Sigma[k] = (diff.T * gamma[k, :]) @ diff / Nk[k] + REG_COV * np.eye(d)
    return w, mu, Sigma


def log_likelihood(X, w, mu, Sigma):
    """l = sum_n log( sum_k w_k f(x_n; μ_k, Σ_k) )."""
    N = X.shape[0]
    K = len(w)
    p = np.zeros(N)
    for k in range(K):
        p += w[k] * gaussian_pdf(X, mu[k], Sigma[k])
    return np.sum(np.log(p + 1e-300))


def run_em(X, kmeans_labels, save_assignments_at=None):
    """
    Initialize γ one-hot from kmeans_labels; compute initial μ, Σ, w.
    Run EM until convergence. save_assignments_at: list of iteration indices (1-based)
    to save (assignments after that iteration). Returns final w, mu, Sigma, assignments, history.
    """
    N, d = X.shape
    K = N_CLUSTERS
    # One-hot γ from K-means
    gamma = np.zeros((K, N))
    for n in range(N):
        gamma[kmeans_labels[n], n] = 1.0
    # Initial μ, Σ, w from this γ
    w, mu, Sigma = m_step(X, gamma)
    assignments_history = []
    ll_history = [log_likelihood(X, w, mu, Sigma)]
    for it in range(1, MAX_ITER + 1):
        gamma = e_step(X, w, mu, Sigma)
        w, mu, Sigma = m_step(X, gamma)
        ll = log_likelihood(X, w, mu, Sigma)
        ll_history.append(ll)
        assign = np.argmax(gamma, axis=0)
        assignments_history.append(assign.copy())
        # Require at least 4 iterations if we need iteration figures 1-4
        min_iters = max(save_assignments_at) if save_assignments_at else 0
        if it >= min_iters and it >= 2 and abs(ll_history[-1] - ll_history[-2]) < TOL_LL:
            break
    return w, mu, Sigma, assignments_history, ll_history


def map_components_to_classes(assignments, true_classes):
    """Best mapping from component index to Head/Ear_Left/Ear_Right by majority."""
    from collections import defaultdict
    comp_to_true = defaultdict(list)
    for a, c in zip(assignments, true_classes):
        comp_to_true[a].append(c)
    comp_to_class = {}
    for k in range(N_CLUSTERS):
        counts = defaultdict(int)
        for c in comp_to_true[k]:
            counts[c] += 1
        comp_to_class[k] = max(counts, key=counts.get)
    return comp_to_class


def main():
    x, y, true_classes = load_cluster_txt(DATA_FILE)
    X = np.column_stack([x, y])
    N = X.shape[0]

    # K-means for initial labels (same as part (a))
    _, kmeans_labels = kmeans2(X, N_CLUSTERS, seed=42, minit="points")

    # EM: save assignments at iterations 1, 2, 3, 4
    save_at = [1, 2, 3, 4]
    w, mu, Sigma, assignments_history, ll_history = run_em(X, kmeans_labels, save_assignments_at=save_at)

    # Final assignment (last iteration)
    final_assign = assignments_history[-1]
    comp_to_class = map_components_to_classes(final_assign, true_classes)
    pred_classes = [comp_to_class[a] for a in final_assign]

    # Scatter: colored by TRUE class (blue-red-green), like part (a)
    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    for cl in CLASS_ORDER:
        mask = [c == cl for c in true_classes]
        ax.scatter(x[mask], y[mask], c=COLORS_TRUE[cl], label=cl, alpha=0.7, s=20)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Cluster data (colored by true class) — GMM/EM")
    ax.legend()
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("cluster_gmm_scatter_true_class.png", dpi=150)
    plt.close(fig)
    print("Saved: cluster_gmm_scatter_true_class.png")

    # Confusion matrix
    n = len(CLASS_ORDER)
    cm = np.zeros((n, n), dtype=int)
    true_idx = {c: i for i, c in enumerate(CLASS_ORDER)}
    for tc, pc in zip(true_classes, pred_classes):
        cm[true_idx[tc], true_idx[pc]] += 1
    print("\nGMM/EM Confusion matrix (rows=true, cols=predicted):")
    header = "          " + " ".join(f"{c:>10}" for c in CLASS_ORDER)
    print(header)
    for i, row_name in enumerate(CLASS_ORDER):
        row_str = " ".join(f"{cm[i, j]:10d}" for j in range(n))
        print(f"{row_name:>10} {row_str}")
    print("\nAccuracies (per true class):")
    for i, c in enumerate(CLASS_ORDER):
        total = cm[i, :].sum()
        correct = cm[i, i]
        acc = correct / total if total else 0
        print(f"  {c}: {correct}/{total} = {acc:.4f}")
    overall = np.trace(cm) / cm.sum()
    print(f"Overall accuracy: {np.trace(cm)}/{cm.sum()} = {overall:.4f}")

    # Iteration figures: class assignments at iterations 1, 2, 3, 4
    for idx, it in enumerate([1, 2, 3, 4]):
        if it > len(assignments_history):
            break
        assign = assignments_history[it - 1]
        fig, ax = plt.subplots(1, 1, figsize=(7, 6))
        for k in range(N_CLUSTERS):
            mask = assign == k
            ax.scatter(x[mask], y[mask], c=COLORS_COMP[k], label=f"Component {k}", alpha=0.7, s=20)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"GMM/EM — class assignments at iteration {it}")
        ax.legend()
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(f"cluster_gmm_iteration_{it}.png", dpi=150)
        plt.close(fig)
        print(f"Saved: cluster_gmm_iteration_{it}.png")

    # Comparative analysis (write to file and print)
    comparison = """
--- Comparative analysis: K-means (Part a) vs GMM/EM (Part b) ---

Differences:
- K-means assumes spherical, equal-sized clusters and assigns each point to the nearest centroid.
- GMM/EM models each component as a Gaussian with its own mean and covariance, so it can capture
  elliptical shapes and different spreads (e.g. Head is larger and more spread than the two ears).

Plot differences:
- On this cluster dataset, the two ears (Ear_Left, Ear_Right) are compact and well separated;
  Head is more diffuse in the center. GMM can fit ellipses to each group, often giving better
  boundaries between Head and the ears. K-means boundaries are Voronoi (linear in 2D), which
  can misclassify points near the boundary.

Performance:
- GMM/EM typically performs better when clusters have different shapes or sizes (as here).
  Compare overall accuracy and per-class accuracy from the confusion matrices of part (a) and
  part (b) to see which method gives higher accuracy on the true labels.
"""
    print(comparison)
    with open("cluster_gmm_vs_kmeans_comparison.txt", "w") as f:
        f.write(comparison)
    print("Saved: cluster_gmm_vs_kmeans_comparison.txt")


if __name__ == "__main__":
    main()
