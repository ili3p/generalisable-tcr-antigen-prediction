import numpy as np
from typing import Union, List, Dict, Tuple


def q_score(
    distance_matrix: Union[np.ndarray, List[List[float]]],
    labels: Union[np.ndarray, List],
    k: int = 10,
    h: float = 0.05,
) -> Tuple[float, Dict]:
    """
    Calculates Q-score as described in Beyond Better Models supplementary.

    Args:
        distance_matrix: A 2D numpy array or list of lists representing the n x n distance matrix.
        labels: A 1D array or list of cluster labels for the n items.
        k: The k-th nearest neighbor to use for intra-cluster distance (default: 10).
        h: The quantile to use for inter-cluster distance (default: 0.05).

    Returns:
        A tuple containing:
            - mean_score: The average score across all valid groups.
            - group_scores: A dictionary mapping each group label to its S_g score.
    """
    dist_mat = np.asarray(distance_matrix)
    labels = np.asarray(labels)
    unique_groups = np.unique(labels)

    group_scores = {}
    valid_scores = []

    for g in unique_groups:
        # Boolean masks for the current group and all other groups
        mask_g = labels == g
        mask_not_g = ~mask_g

        n_g = np.sum(mask_g)

        # Groups containing fewer than k+1 items cannot be evaluated
        if n_g < k + 1:
            group_scores[g] = np.nan
            continue

        # If there are no other groups to compare to, separation is undefined
        if np.sum(mask_not_g) == 0:
            group_scores[g] = np.nan
            continue

        # 1. Intra-cluster distances (cohesion)
        submat_intra = dist_mat[mask_g][:, mask_g]
        intra_sorted = np.sort(submat_intra, axis=1)
        d_intra_k = intra_sorted[:, k]
        numerator = np.quantile(d_intra_k, 0.95)

        # 2. Inter-cluster distances (separation)
        # Extract the submatrix of distances from group g to all other groups
        submat_inter = dist_mat[mask_g][:, mask_not_g]

        # Flatten the 2D submatrix into a 1D array of ALL possible pairwise distances
        all_inter_distances = submat_inter.flatten()

        # Take the h-quantile of the entire flattened array
        denominator = np.quantile(all_inter_distances, h)

        # 3. Calculate R_g and S_g
        if denominator == 0:
            # Prevent division by zero if h-quantile is exactly 0
            S_g = 0.0
        else:
            R_g = numerator / denominator
            S_g = 1.0 / (1.0 + R_g)

        group_scores[g] = S_g
        valid_scores.append(S_g)

    # Calculate overall mean score (ignoring groups that were too small)
    mean_score = np.mean(valid_scores) if valid_scores else np.nan

    return mean_score, group_scores


if __name__ == "__main__":
    from scipy.spatial.distance import cdist
    import pandas as pd

    demo_data = pd.read_csv("./q_score_demo_data.csv.xz", engine="pyarrow")
    pts = demo_data[["x", "y"]]
    lbl = demo_data["epitope"]
    distance_matrix = cdist(pts, pts, metric="euclidean")
    print(q_score(distance_matrix, lbl))
