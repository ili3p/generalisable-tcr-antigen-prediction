import multiprocessing as mp
import os
import random

import editdistance
import numpy as np
import pandas as pd
import torch
from tqdm import trange

SEED = int(os.environ.get("SEED", 139))
random.seed(SEED)
torch.manual_seed(SEED)

N_CPUS = mp.cpu_count()


# Global reference for worker processes to prevent redundant memory copying
_shared_right_values = None


def _init_worker(right_values):
    """Initializes the shared memory space for a worker."""
    global _shared_right_values
    _shared_right_values = right_values


def _cmp_row(left_row):
    """
    Computes distances between one left row and ALL right rows.
    Executes entirely within the worker to minimize IPC.
    """
    global _shared_right_values
    m = len(_shared_right_values)
    cols = len(left_row)

    row_distances = [0] * m
    for i in range(m):
        dist = 0
        right_row = _shared_right_values[i]
        for c in range(cols):
            dist += editdistance.eval(left_row[c], right_row[c])
        row_distances[i] = dist

    return row_distances


def get_distances(full_left_df, full_right_df):
    left_df = full_left_df.iloc[:, 4:]
    right_df = full_right_df.iloc[:, 4:]

    n = left_df.shape[0]

    left_values = left_df.values
    right_values = right_df[left_df.columns].values

    # chunksize batches rows sent to workers.
    # Factor of 4 ensures tasks are distributed evenly across all 64 cores.
    chunksize = max(1, n // (N_CPUS * 4))

    # Initialize the pool, pushing right_values to each core just once
    with mp.Pool(
        processes=N_CPUS, initializer=_init_worker, initargs=(right_values,)
    ) as pool:
        # pool.imap is highly memory efficient and guarantees ordered results
        distances = list(pool.imap(_cmp_row, left_values, chunksize=chunksize))

    return np.array(distances, dtype=np.int32)


def compute_AUC(dp_raw, dn):
    dp = torch.sort(dp_raw, dim=1).values
    n_pos = dp.shape[1]
    n_neg = dn.shape[1]

    if n_pos == 0 or n_neg == 0:
        return torch.full((dp.shape[0],), float("nan"), device=dp.device)

    counts = torch.searchsorted(dp, dn, right=True)
    valid_pairs = counts.sum(dim=1, dtype=torch.float32)
    auc = valid_pairs / (n_pos * n_neg)

    return auc



def score(pos, neg, n_samples=10_000):
    print(f"Pos: {pos.shape[0]:12,d}")
    print(f"Neg: {neg.shape[0]:12,d}")
    n = pos.shape[0]
    m = neg.shape[0]
    n_s = min(min(n, m), n_samples)

    pos_idx = torch.rand(n).topk(n_s, largest=False, sorted=False)
    neg_idx = torch.rand(m).topk(n_s, largest=False, sorted=False)

    pos_samples = pos.iloc[pos_idx.indices]
    neg_samples = neg.iloc[neg_idx.indices]

    d_pos = get_distances(pos_samples, pos_samples)
    d_pos = torch.from_numpy(d_pos[np.triu_indices_from(d_pos, k=1)]).flatten()[None]

    d_neg = get_distances(pos_samples, neg_samples)
    d_neg = torch.from_numpy(d_neg).flatten()[None]

    print(f"Comparing {d_pos.shape[1]: 12,d} positive distances")
    print(f"       vs {d_neg.shape[1]: 12,d} negative distances")

    results = dict(auc_100=compute_AUC(d_pos, d_neg).item())
    print(f"{results['auc_100']:.3f}")

    return results


def score_against_others(pos, neg, other, n_samples=10_000):
    print(f"Pos: {pos.shape[0]:12,d}")
    print(f"Neg: {neg.shape[0]:12,d}")
    print(f"Oth: {other.shape[0]:12,d}")
    n = min(pos.shape[0], n_samples)
    m = min(neg.shape[0], n_samples)
    o = min(other.shape[0], n_samples)

    pos_idx = torch.rand(pos.shape[0]).topk(n, largest=False, sorted=False)
    neg_idx = torch.rand(neg.shape[0]).topk(m, largest=False, sorted=False)
    oth_idx = torch.rand(other.shape[0]).topk(o, largest=False, sorted=False)

    pos_samples = pos.iloc[pos_idx.indices]
    neg_samples = neg.iloc[neg_idx.indices]
    oth_samples = other.iloc[oth_idx.indices]

    d_pos = get_distances(pos_samples, oth_samples)
    d_pos = torch.from_numpy(d_pos).flatten()[None]

    d_neg = get_distances(pos_samples, neg_samples)
    d_neg = torch.from_numpy(d_neg).flatten()[None]

    print(f"Comparing {d_pos.shape[1]: 12,d} positive distances")
    print(f"       vs {d_neg.shape[1]: 12,d} negative distances")

    results = dict(auc_100=compute_AUC(d_pos, d_neg).item())
    print(f"{results['auc_100']:.3f}")

    return results


tcr_cols = ["cdr1.a", "cdr2.a", "cdr1.b", "cdr2.b", "cdr3.a", "cdr3.b"]


def to_ed_format(df):
    out = df[tcr_cols].drop_duplicates().copy()
    for c in out:
        out[c] = out[c].str.replace(".", "")

    return out


vdjdb = pd.read_csv("../vdjdb_full_df.csv")

own_binders = pd.read_csv("../binder_clones.csv")
own_cc_binders = own_binders[
    own_binders["cdr2.b"].eq("SVGAGI") & own_binders["cdr2.a"].eq("IQSSQRE")
].copy()
own_non_binders = pd.read_csv("../non_binder_clones.csv")
own_cc_non_binders = own_non_binders[
    own_non_binders["cdr2.b"].eq("SVGAGI") & own_non_binders["cdr2.a"].eq("IQSSQRE")
].copy()
ref_mask = vdjdb["reference.id"].eq("PMID:40498839")
paper_binders = vdjdb[ref_mask].copy()
cluster = paper_binders["cluster"].iloc[0]
vdjdb_non_binders = vdjdb[~vdjdb["cluster"].eq(cluster)].copy()

vdjdb_other_binders = vdjdb[vdjdb["cluster"].eq(cluster) & ~ref_mask].copy()

own_binders = to_ed_format(own_binders)
own_cc_binders = to_ed_format(own_cc_binders)
own_non_binders = to_ed_format(own_non_binders)
own_cc_non_binders = to_ed_format(own_cc_non_binders)
vdjdb_other_binders = to_ed_format(vdjdb_other_binders)
vdjdb_non_binders = to_ed_format(vdjdb_non_binders)

n_trials = 100

all_binders = pd.concat((own_cc_binders, vdjdb_other_binders), axis=0)

group_1 = [
    score(all_binders, vdjdb_non_binders) for _ in trange(n_trials, desc="Group 1")
]
pd.DataFrame(group_1).to_csv("results/ed0_group1.csv")

group_2 = [
    score(own_cc_binders, own_cc_non_binders) for _ in trange(n_trials, desc="Group 2")
]
pd.DataFrame(group_2).to_csv("results/ed0_group2.csv")

group_3 = [
    score_against_others(own_cc_binders, own_cc_non_binders, other=vdjdb_other_binders)
    for _ in trange(n_trials, desc="Group 3")
]
pd.DataFrame(group_3).to_csv("results/ed0_group3.csv")
