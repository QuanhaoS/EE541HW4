#!/usr/bin/env python3
"""
HW4 Problem 1 Part (a): K-Means Clustering on cluster.txt.
Uses regex to filter valid lines; 3 clusters labeled Head, Ear_Right, Ear_Left.
Scatter plot colored by true class; confusion matrix vs K-Means predictions.
"""

import re
import numpy as np
from scipy.cluster.vq import kmeans2
import matplotlib.pyplot as plt

DATA_FILE = "cluster.txt"
N_CLUSTERS = 3
CLASS_ORDER = ["Head", "Ear_Left", "Ear_Right"]  # for consistent ordering
COLORS_TRUE = {"Head": "blue", "Ear_Left": "red", "Ear_Right": "green"}


def load_cluster_txt(path: str):
    """
    Load x, y, class from path. Use regex to keep only valid lines
    (two floats + class token). Normalize class to Head, Ear_Left, Ear_Right.
    """
    # Valid line: optional whitespace, float, whitespace, float, whitespace, word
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


def map_clusters_to_classes(kmeans_labels, true_classes):
    """Assign each cluster id (0,1,2) to Head, Ear_Left, Ear_Right by majority vote."""
    from collections import defaultdict
    cluster_to_true = defaultdict(list)
    for k, c in zip(kmeans_labels, true_classes):
        cluster_to_true[k].append(c)
    # For each cluster, pick the majority class
    cluster_to_class = {}
    for k in range(N_CLUSTERS):
        counts = defaultdict(int)
        for c in cluster_to_true[k]:
            counts[c] += 1
        cluster_to_class[k] = max(counts, key=counts.get)
    return cluster_to_class


def main():
    x, y, true_classes = load_cluster_txt(DATA_FILE)
    X = np.column_stack([x, y])

    # K-Means with 3 clusters
    centroids, kmeans_labels = kmeans2(X, N_CLUSTERS, seed=42, minit="points")

    # Map cluster ids to Head / Ear_Left / Ear_Right
    cluster_to_class = map_clusters_to_classes(kmeans_labels, true_classes)
    pred_classes = [cluster_to_class[k] for k in kmeans_labels]

    # Scatter: color by TRUE class (BLUE=Head, RED=Ear_Left, GREEN=Ear_Right)
    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    for cl in CLASS_ORDER:
        mask = [c == cl for c in true_classes]
        ax.scatter(x[mask], y[mask], c=COLORS_TRUE[cl], label=cl, alpha=0.7, s=20)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Cluster data (colored by true class)")
    ax.legend()
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("cluster_scatter_true_class.png", dpi=150)
    plt.close(fig)
    print("Saved: cluster_scatter_true_class.png")

    # Confusion matrix: rows = true class, columns = predicted class
    n = len(CLASS_ORDER)
    cm = np.zeros((n, n), dtype=int)
    true_idx = {c: i for i, c in enumerate(CLASS_ORDER)}
    pred_idx = true_idx
    for tc, pc in zip(true_classes, pred_classes):
        cm[true_idx[tc], pred_idx[pc]] += 1

    # Print confusion matrix and accuracies
    print("\nConfusion matrix (rows=true, cols=predicted):")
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


if __name__ == "__main__":
    main()
